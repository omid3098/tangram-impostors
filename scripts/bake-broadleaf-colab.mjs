import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, renameSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { availableParallelism } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { lockedViews, prepareContinuousAtlas, continuousWorker, replayFrozen, auditLockedViews } from './cutout-baker';
import { selectTangramRow } from '../src/core/octahedral';
import { encodeFineAtlasCertificate, decodeFineAtlasCertificate, validateLiveFineAtlasCertificate, validateTangramRowBytes } from '../src/core/cutout-layout';
import { BROADLEAF_NEAR_SPLIT_R as split, tangramRowCount, TANGRAM_BYTES_PER_ROW as stride } from '../src/core/types';
import { projectPilot } from './broadleaf-projection.mjs';

const path = name => fileURLToPath(new URL(name, import.meta.url));
const count = tangramRowCount(split);

if (!isMainThread) {
  const local = continuousWorker(workerData.atlas, 'broadleaf', split);
  parentPort.postMessage(workerData.rows.map(local.bake));
} else {
  await run();
}

async function run() {
  const argv = process.argv.slice(2);
  const option = argv.indexOf('--workers');
  const workers = option === -1 ? availableParallelism() : Number(argv.splice(option, 2)[1]);
  assert(Number.isInteger(workers) && workers > 0, 'Invalid --workers');
  assert(argv.length === 0 || (argv.length === 1 && ['--pilot', '--smoke'].includes(argv[0])), 'Use --smoke, --pilot or no mode');
  const smoke = argv.includes('--smoke'), pilot = argv.includes('--pilot');
  const { previous, reference } = JSON.parse(readFileSync(path('broadleaf-input.json'), 'utf8'));
  const [alpha, depth] = ['alpha', 'depth'].map(k => gunzipSync(readFileSync(path('broadleaf-' + k + '.gz'))));
  const atlas = prepareContinuousAtlas('broadleaf', alpha, depth);
  assert.deepEqual(gunzipSync(Buffer.from(previous.atlas, 'base64')), Buffer.from(atlas.certificate));
  const fineCert = encodeFineAtlasCertificate({ grid: 8, tileSize: 256, ...atlas.fine });
  const fineCertificateBytes = decodeFineAtlasCertificate(fineCert).byteLength;
  assert(fineCertificateBytes <= 45 * 1024);
  for (const [a, d] of [[alpha, depth], [atlas.albedoBytes, atlas.normalDepthBytes]]) {
    const validation = validateLiveFineAtlasCertificate(fineCert, a, d);
    assert(validation.valid, validation.reason);
  }
  for (const key of ['albedoBytes', 'normalDepthBytes', 'certificate']) {
    const shared = new Uint8Array(new SharedArrayBuffer(atlas[key].byteLength));
    shared.set(atlas[key]); atlas[key] = shared;
  }
  const views = lockedViews(split), pose = reference.marked.pose;
  const marked = { ...selectTangramRow(pose.dir, pose.distance, split), dir: pose.dir, inverse: 1 / pose.distance };
  const frozen = [0.42214978036841666, 0.7328310297614472, 0.5336180701153911];
  const frozenPairs = [[0.3285331926342575, 4186], [1 / 4.25, 2394]];
  for (const [inverse, expected] of frozenPairs) assert.equal(selectTangramRow(frozen, 1 / inverse, split).rowIndex, expected);
  const ids = smoke ? [0, 3360] : pilot ? [...new Set([marked.rowIndex, ...frozenPairs.map(f => f[1]), ...views.map(v => v.rowIndex)])]
    : Array.from({ length: count }, (_, i) => i);
  const parallel = Math.min(workers, ids.length);
  const batches = await Promise.all(Array.from({ length: parallel }, (_, slot) => new Promise((ok, fail) => {
    const task = new Worker(new URL(import.meta.url), { workerData: { atlas, rows: ids.filter((_, i) => i % parallel === slot) } });
    task.once('error', fail);
    task.once('message', ok);
    task.once('exit', code => fail(Error('Worker exited before returning rows: ' + code)));
  })));
  const rows = batches.flat(), lookup = new Map(rows.map(r => [r.row, r]));
  assert.equal(lookup.size, ids.length);
  const bytes = Buffer.alloc(count * stride, 255);
  for (const id of ids) {
    const result = lookup.get(id);
    assert(result?.clearance > 0 && result.angle >= 18 && result.guardAngle >= 18);
    bytes.set(result.bytes, id * stride);
    assert(validateTangramRowBytes(bytes, id).row?.valid);
  }
  if (smoke) { console.log(JSON.stringify({ rows: ids, guardsPerRow: 385, fineCertificateBytes })); return; }
  const frozenChecks = frozenPairs.map(([inverse, row]) => ({
    row, inverse, cpu: replayFrozen(lookup.get(row).bytes, atlas.albedoBytes, atlas.normalDepthBytes, false, inverse),
    radeon: replayFrozen(lookup.get(row).bytes, alpha, depth, false, inverse), misses: 0
  }));
  const histogram = list => [3, 4, 5, 6].map(n => list.filter(v => lookup.get(v.rowIndex).triCount === n).length);
  const markedFit = lookup.get(marked.rowIndex), markedMesh = validateTangramRowBytes(markedFit.bytes, 0).row;
  const maxY = Math.max(...markedMesh.vertices.map(v => v[1])), certifiedMaxY = markedFit.certifiedMaxY;
  const summary = { ...projectPilot(reference, previous, bytes, views, marked, split),
    maxY, certifiedMaxY, apexOvershootPx: Math.max(0, maxY - certifiedMaxY) * pose.height /
      (Math.tan(Math.PI / 10) * pose.distance * ((1 - 8 / 256) / 1.03)),
    hist64: histogram(views), hist85: histogram(views.filter(v => v.el === 85)), frozenChecks,
    minAngle: Math.min(...rows.map(r => r.angle)), minGuardAngle: Math.min(...rows.map(r => r.guardAngle)),
    minClearanceUv: Math.min(...rows.map(r => r.clearance)), rowCount: rows.length, fineCertificateBytes,
    meanFitMsPerRow: rows.reduce((total, row) => total + row.fitMs, 0) / rows.length };
  const gates = { sky: summary.emptyReductionPct >= 26, trunk: summary.trunkReductionPct >= 16,
    lowerCrown: summary.lowerCrownReductionPct >= 25, crownTip: summary.apexOvershootPx < 4,
    adaptive: summary.hist64[3] <= 48 && summary.hist85[3] <= 4 };
  console.log(JSON.stringify({ ...summary, gates }));
  if (pilot) {
    writeFileSync(path('broadleaf-pilot.json'), JSON.stringify({ ...summary, gates }, null, 2));
    assert(Object.values(gates).every(Boolean), 'Pilot missed quality gates');
    assert(summary.meanFitMsPerRow <= 45, 'Pilot exceeded 45 ms per row in the fitter');
    return;
  }
  const legacy = previous.cutoutLutGzipBase64 ? gunzipSync(Buffer.from(previous.cutoutLutGzipBase64, 'base64')) : Buffer.from(previous.lut, 'base64');
  const coverage = auditLockedViews('broadleaf', atlas, bytes, legacy, undefined, split).coverage;
  summary.radeonLocked = auditLockedViews('broadleaf', { albedoBytes: alpha, normalDepthBytes: depth }, bytes, legacy, undefined, split).coverage;
  const quality = { minAngleDeg: summary.minAngle, minAngleGuard48Deg: summary.minGuardAngle, minAngleGuard24Deg: summary.minGuardAngle,
    minAngleRuntimeGuardDeg: summary.minGuardAngle, maxTestedGuard: 0.375, minActiveTriangles: Math.min(...rows.map(r => r.triCount)),
    maxAspect: Math.max(...rows.map(r => r.aspect)), maxSlope: Math.max(...rows.map(r => r.slope)), sliverCount: 0,
    activeTriangles: rows.reduce((n, r) => n + r.triCount, 0), totalRows: count, certifiedModes: 'blend+parallax', fineCertificateBytes };
  const payload = { nearSplitR: split, tangramV3Base64: bytes.toString('base64'), atlas: previous.atlas, fineCert,
    cutoutLutGzipBase64: gzipSync(legacy, { level: 9 }).toString('base64'), quality, coverage };
  const pending = path('broadleaf-candidate.json');
  writeFileSync(pending, JSON.stringify({ payload, summary, gates }));
  for (const source of ['cpu', 'radeon']) {
    for (const clipped of [false, true]) {
      const check = spawnSync(process.execPath, [path('holdout-broadleaf-colab.mjs'), pending, source, ...(clipped ? ['--clipped'] : [])],
        { encoding: 'utf8', windowsHide: true });
      if (check.error) throw check.error;
      if (clipped) {
        assert(check.status === 1 && /Dense holdout lost reference pixels/.test(check.stderr) &&
          /"tangram6CutoffPx":[1-9]/.test(check.stderr), 'Invalid negative control: ' + check.stderr);
      } else {
        assert.equal(check.status, 0, check.stderr);
        summary[source + 'Holdout'] = JSON.parse(check.stdout);
      }
    }
  }
  assert(Object.values(gates).every(Boolean), 'Quality gates failed; see candidate and metrics');
  writeFileSync(pending, JSON.stringify({ payload, summary, gates }));
  renameSync(pending, path('broadleaf-result.json'));
}
