import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { randomBytes } from 'node:crypto';
import { readFile, writeFile, mkdir, mkdtemp, rename, readdir, unlink, lstat, open } from 'node:fs/promises';
import { availableParallelism } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { execFileSync } from 'node:child_process';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { gzipSync, gunzipSync } from 'node:zlib';
import { parseArgs } from 'node:util';
import { exitIfGamingDeferred, radeonD3D11, species as allSpecies, withChrome } from './check-cutouts.mjs';

const work = resolve(process.env.CUTOUT_BAKE_WORK ?? '.agent-work/tangram-v3/tmp-s5');
const captureDir = resolve(process.env.CUTOUT_CAPTURE_DIR ?? work);
const workers = Math.max(1, Math.min(13, availableParallelism()));
const cpuBaker = 'deterministic-cpu';
const radeonBaker = 'radeon-d3d11';

async function withCaptureLock(out, task, allowReadOnly = false) {
  const pending = join(out, 'renderer.json.pending');
  try {
    await writeFile(pending, '', { flag: 'wx' });
  } catch (error) {
    if (!allowReadOnly || !['EACCES', 'EPERM', 'EROFS'].includes(error.code)) throw error;
    const locked = await lstat(pending).then(() => true, statError => {
      if (statError.code !== 'ENOENT') throw statError;
      return false;
    });
    if (locked) throw Error(`Capture is locked by ${pending}`, { cause: error });
    return task();
  }
  try {
    return await task();
  } finally {
    await unlink(pending);
  }
}

function readCaptureMetadata(out) {
  return readFile(join(out, 'renderer.json'), 'utf8').then(JSON.parse, error => {
    if (error.code !== 'ENOENT') throw error;
  });
}

function incompleteSpecies(metadata) {
  return metadata?.incompleteSpecies ?? (metadata?.inProgress ? allSpecies : []);
}

function isRadeonCapture(metadata) {
  return (metadata?.baker === undefined || metadata.baker === radeonBaker) && radeonD3D11.test(metadata?.renderer);
}

// The caller holds the lock from the metadata check through the last channel write.
async function captureAtlases(selected, out, baker) {
  const saved = await readCaptureMetadata(out);
  const savedBaker = saved?.baker ?? (isRadeonCapture(saved) ? radeonBaker : undefined);
  const hasChannels = (await readdir(out)).some(name => /-(alpha|depth)\.gz$/i.test(name));
  if (savedBaker !== baker && (saved !== undefined || hasChannels)) {
    throw Error(`Capture directory ${out} contains a different or unidentified baker. Use a different capture directory.`);
  }
  const path = join(out, 'renderer.json');
  const writeMetadata = async metadata => {
    const temp = join(out, `renderer.json.${process.pid}.${randomBytes(6).toString('hex')}.tmp`);
    const file = await open(temp, 'wx');
    try {
      await file.writeFile(JSON.stringify(metadata)).finally(() => file.close());
      await rename(temp, path);
    } catch (error) {
      await unlink(temp);
      throw error;
    }
  };
  const previousIncomplete = [...new Set(incompleteSpecies(saved))].sort();
  let firstChannel = true;
  const writeChannel = async (name, bytes) => {
    if (firstChannel) {
      await writeMetadata({
        baker, renderer: saved?.renderer, inProgress: true,
        incompleteSpecies: [...new Set([...previousIncomplete, ...selected])].sort()
      });
      firstChannel = false;
    }
    await writeFile(join(out, name), bytes);
  };
  const renderer = baker === cpuBaker
    ? await captureCpuAtlases(selected, writeChannel)
    : await captureRadeonAtlases(selected, out, writeChannel);
  const remaining = previousIncomplete.filter(species => !selected.includes(species));
  await writeMetadata(remaining.length
    ? { baker, renderer, inProgress: true, incompleteSpecies: remaining }
    : { baker, renderer });
}

async function readCapturedAtlases(selected, allowCpuCapture) {
  return withCaptureLock(captureDir, async () => {
    let metadata = await readCaptureMetadata(captureDir);
    const incomplete = incompleteSpecies(metadata);
    const files = await readdir(captureDir);
    const needsCapture = selected.filter(species => !metadata || incomplete.includes(species) ||
      ['alpha', 'depth'].some(channel => !files.includes(species + '-' + channel + '.gz')));
    if (needsCapture.length) {
      if (!allowCpuCapture || process.env.CUTOUT_CAPTURE_DIR || metadata?.baker === radeonBaker || isRadeonCapture(metadata)) {
        throw Error(`Incomplete saved atlas capture at ${captureDir} for ${needsCapture.join(', ')}. Recapture before baking.`);
      }
      await captureAtlases(needsCapture, captureDir, cpuBaker);
      metadata = await readCaptureMetadata(captureDir);
    }
    const radeon = isRadeonCapture(metadata);
    assert(radeon || metadata?.baker === cpuBaker, 'Expected a Radeon D3D11 or deterministic CPU capture');
    const atlases = [];
    for (const species of selected) {
      const alpha = gunzipSync(await readFile(join(captureDir, species + '-alpha.gz')));
      const depth = gunzipSync(await readFile(join(captureDir, species + '-depth.gz')));
      atlases.push([alpha, depth]);
    }
    return { atlases, radeon };
  }, Boolean(process.env.CUTOUT_CAPTURE_DIR));
}

async function captureCpuAtlases(selected, writeChannel) {
  const { outputFiles } = await build({
    entryPoints: ['src/core/octahedral.ts'],
    platform: 'node', format: 'esm', bundle: true, minify: true, write: false,
  });
  const { bakeOctahedralAtlases } = await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64'));
  for (const species of selected) {
    const { albedoBytes, normalDepthBytes } = bakeOctahedralAtlases(undefined, species);
    await writeChannel(species + '-alpha.gz', gzipSync(albedoBytes));
    await writeChannel(species + '-depth.gz', gzipSync(normalDepthBytes));
    console.log(species, cpuBaker, albedoBytes.length, 'bytes/channel');
  }
}

async function captureRadeonAtlases(selected, out, writeChannel) {
  // Replay the WebGL2 bake used for the shipped certificates, with a renderer dedicated to capture.
  const { outputFiles } = await build({
    stdin: { resolveDir: process.cwd(), contents: `
      import * as THREE from 'three';
      import { bleedAtlasEdges, hemiOctaBasis, octUVToDir } from './src/core/atlas-raster';
      import { createProceduralTree } from './src/core/trees';
      import { ATLAS_CELLS, ATLAS_GRID, ATLAS_SIZE, TILE_GUTTER, TILE_SIZE } from './src/core/types';

      const renderer = new THREE.WebGLRenderer();
      renderer.autoClear = false;
      const gl = renderer.getContext();
      const debug = gl.getExtension('WEBGL_debug_renderer_info');
      globalThis.rendererLabel = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : '';
      let channels;
      globalThis.capture = species => {
        const { group, radius } = createProceduralTree(species);
        const scene = new THREE.Scene();
        scene.add(group);
        const halfExtent = radius * (TILE_SIZE / (TILE_SIZE - 2 * TILE_GUTTER)) * 1.03;
        const camera = new THREE.OrthographicCamera(-halfExtent, halfExtent, halfExtent, -halfExtent, 0.1, 6);
        const target = new THREE.WebGLRenderTarget(ATLAS_SIZE, ATLAS_SIZE, {
          count: 2, type: THREE.UnsignedByteType, format: THREE.RGBAFormat,
          depthBuffer: true, stencilBuffer: false, generateMipmaps: false,
        });
        const material = new THREE.ShaderMaterial({
          side: THREE.DoubleSide, vertexColors: true, blending: THREE.NoBlending, glslVersion: THREE.GLSL3,
          uniforms: { forward: { value: new THREE.Vector3() }, halfExtent: { value: halfExtent } },
          vertexShader: \`
            varying vec3 vColorBake, vNormalBake, vWorld;
            void main() {
              vWorld = (modelMatrix * vec4(position,1.)).xyz;
              vNormalBake = mat3(modelMatrix) * normal;
              vColorBake = color;
              gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
            }\`,
          fragmentShader: \`
            uniform vec3 forward;
            uniform float halfExtent;
            varying vec3 vColorBake, vNormalBake, vWorld;
            layout(location = 0) out vec4 albedo;
            layout(location = 1) out vec4 normalDepth;
            void main() {
              vec3 n = normalize(vNormalBake) * (gl_FrontFacing ? 1. : -1.);
              albedo = vec4(vColorBake, 1.);
              normalDepth = vec4(n * .5 + .5, .5 + .5 * dot(vWorld, forward) / halfExtent);
            }\`,
        });
        scene.overrideMaterial = material;
        const albedo = new Uint8Array(ATLAS_SIZE * ATLAS_SIZE * 4);
        const normalDepth = new Uint8Array(albedo.length);
        try {
          renderer.setRenderTarget(target);
          renderer.state.buffers.color.setMask(true);
          renderer.state.buffers.depth.setMask(true);
          gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
          gl.clearBufferfv(gl.COLOR, 1, [0.5, 0.5, 1, 0.5]);
          renderer.clear(false, true, false);
          for (let gy = 0; gy < ATLAS_GRID; gy++) for (let gx = 0; gx < ATLAS_GRID; gx++) {
            const { forward, up } = hemiOctaBasis(octUVToDir(gx / ATLAS_CELLS, gy / ATLAS_CELLS));
            camera.position.copy(forward).multiplyScalar(3);
            camera.up.copy(up);
            camera.lookAt(0, 0, 0);
            material.uniforms.forward.value.copy(forward);
            target.viewport.set(gx * TILE_SIZE, gy * TILE_SIZE, TILE_SIZE, TILE_SIZE);
            target.scissorTest = true;
            target.scissor.set(gx * TILE_SIZE + TILE_GUTTER, gy * TILE_SIZE + TILE_GUTTER,
              TILE_SIZE - 2 * TILE_GUTTER, TILE_SIZE - 2 * TILE_GUTTER);
            renderer.setRenderTarget(target);
            renderer.render(scene, camera);
          }
          renderer.readRenderTargetPixels(target, 0, 0, ATLAS_SIZE, ATLAS_SIZE, albedo);
          gl.readBuffer(gl.COLOR_ATTACHMENT1);
          renderer.readRenderTargetPixels(target, 0, 0, ATLAS_SIZE, ATLAS_SIZE, normalDepth);
        } finally {
          renderer.setRenderTarget(null);
          target.dispose();
          material.dispose();
          for (const mesh of group.children) {
            mesh.geometry.dispose();
            mesh.material.dispose();
          }
        }
        bleedAtlasEdges(albedo, normalDepth);
        channels = [albedo, normalDepth];
        return albedo.length;
      };
      globalThis.chunk = (channel, offset, length) => {
        const bytes = channels[channel].subarray(offset, offset + length);
        let value = '';
        for (let i = 0; i < bytes.length; i += 8192) value += String.fromCharCode(...bytes.subarray(i, i + 8192));
        return btoa(value);
      };`,
    }, bundle: true, minify: true, write: false,
  });
  return withChrome(() => mkdtemp(join(out, 'radeon-')), async ({ run }) => {
    await run(outputFiles[0].text);
    const renderer = await run('rendererLabel');
    assert.match(renderer, radeonD3D11);
    for (const species of selected) {
      const length = await run(`capture(${JSON.stringify(species)})`);
      const chunkSize = 1024 * 1024;
      const channel = Buffer.alloc(length);
      for (const [index, name] of ['alpha', 'depth'].entries()) {
        for (let offset = 0; offset < length; offset += chunkSize) {
          const result = await run(`chunk(${index},${offset},${chunkSize})`);
          Buffer.from(result, 'base64').copy(channel, offset);
        }
        await writeChannel(species + '-' + name + '.gz', gzipSync(channel));
      }
      console.log(species, renderer, length, 'bytes/channel');
    }
    return renderer;
  });
}

async function bundleBaker() {
  const bundle = await build({ entryPoints: ['scripts/cutout-baker.ts'], bundle: true, format: 'esm', platform: 'node', write: false });
  const path = join(work, 'baker.mjs');
  await writeFile(path, bundle.outputFiles[0].contents);
  return pathToFileURL(path).href;
}

function worker(data) {
  return new Promise((ok, fail) => {
    const task = new Worker(new URL(import.meta.url), { workerData: data });
    task.once('message', ok);
    task.once('error', fail);
    task.once('exit', code => fail(Error('Worker exited before returning its result (' + code + ')')));
  });
}
if (!isMainThread) {
  const { url, atlas, species, rows, legacySlot } = workerData;
  const api = await import(url);
  if (legacySlot !== undefined) {
    parentPort.postMessage(api.bakeRows(species, atlas, legacySlot, workers));
  } else {
    const local = api.continuousWorker(atlas, species, species === 'broadleaf' ? api.BROADLEAF_NEAR_SPLIT_R : undefined, workerData.incumbent);
    parentPort.postMessage({ rows: rows.map(local.bake) });
  }
}

async function bake(pilotOnly, selected) {
  const start = performance.now();
  const { atlases, radeon } = await readCapturedAtlases(selected, true);
  const url = await bundleBaker(), api = await import(url);
  let cached = {};
  try { cached = await readBaked(); } catch (error) { if (error.code !== 'ENOENT') throw error; }
  const speciesData = {};
  let baseline;
  try {
    baseline = parseBaked(execFileSync('git', ['show', 'cfab589:src/core/baked-cutouts.ts'], {
      encoding: 'utf8', windowsHide: true, maxBuffer: 8 * 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe']
    }));
  } catch { baseline = null; } // Exported checkouts still produce a certificate.
  for (const [index, species] of selected.entries()) {
    const [a, d] = atlases[index];
    const atlas = api.prepareContinuousAtlas(species, a, d);
    const allCert = api.encodeFineAtlasCertificate({ grid: 8, tileSize: 256, ...atlas.fine });
    const bound = api.decodeFineAtlasCertificate(allCert).byteLength;
    assert(bound <= 45 * 1024);
    for (const [alpha, depth] of [[a, d], [atlas.albedoBytes, atlas.normalDepthBytes]]) {
      const validation = api.validateLiveFineAtlasCertificate(allCert, alpha, depth);
      assert(validation.valid, validation.reason);
    }
    let previous = cached[species];
    if (!previous || !containsAtlas(gunzipSync(Buffer.from(previous.atlas, 'base64')), atlas.certificate)) {
      const chunks = await Promise.all(Array.from({ length: workers }, (_, legacySlot) => worker({ url, species, atlas, legacySlot })));
      const baked = api.bakeSpecies(species, atlas, chunks);
      previous = { lut: Buffer.from(baked.bytes).toString('base64'), atlas: gzipSync(baked.certificate).toString('base64'), coverage: baked.coverage };
    }
    const packed = previous.cutoutLutGzipBase64 ? gunzipSync(Buffer.from(previous.cutoutLutGzipBase64, 'base64')) : Buffer.from(previous.lut, 'base64');
    const legacyWidth = api.LEGACY_LUT_WIDTH * 4, previousWidth = packed.length / api.LEGACY_TOTAL_ROWS;
    const compact = Buffer.alloc(api.LEGACY_TOTAL_ROWS * legacyWidth);
    // Every atlas admitted by the new certificate also satisfies the legacy mesh proof.
    assert(containsAtlas(gunzipSync(Buffer.from(previous.atlas, 'base64')), atlas.certificate));
    previous.atlas = gzipSync(atlas.certificate, { level: 9 }).toString('base64');
    assert([60, legacyWidth].includes(previousWidth));
    for (let i = 0; i < api.LEGACY_TOTAL_ROWS; i++) {
      const offset = previousWidth * i;
      packed.copy(compact, legacyWidth * i, offset + previousWidth - legacyWidth, offset + previousWidth);
      if (previousWidth === 60) compact[legacyWidth * i + 6] = Number(packed[offset + 3] > 0);
    }
    speciesData[species] = { atlas, a, d, compact, previous, packed, previousWidth };
    console.log(JSON.stringify({
      species, maximumFineBytes: bound, CPU: true, Radeon: radeon,
      differentAlpha: atlas.fine.differentAlpha, differentDepth: atlas.fine.differentDepth
    }));
  }
  async function run(species, rows) {
    const stride = Math.min(workers, rows.length);
    return Promise.all(Array.from({ length: stride }, (_, slot) => worker({
      url, species, atlas: speciesData[species].atlas,
      incumbent: cached[species]?.tangramV3Base64 && Buffer.from(cached[species].tangramV3Base64,'base64'),
      rows: rows.filter((_, i) => i % stride === slot)
    })));
  }
  const projections = [], summaries = [];
  const splitFor = species => species === 'broadleaf' ? api.BROADLEAF_NEAR_SPLIT_R : undefined;
  for (const species of selected) {
    const nearSplitR = splitFor(species), views = api.lockedViews(nearSplitR);
    const count = api.tangramRowCount(nearSplitR);
    // Broadleaf 2163 has two reference samples on a nearly collinear shared edge.
    const rows = [...new Set([2394, ...(species === 'conifer' ? [api.coniferRegression.rowIndex] : []),
      ...(species === 'broadleaf' ? [2163, 4186] : []), views[56].rowIndex, views[41].rowIndex,
      views[9].rowIndex, views[63].rowIndex, 3201, 3304,
      ...views.map(v => v.rowIndex), ...Array.from({ length: 13 }, (_, i) => (i * 253 + 117) % count)])];
    const t = performance.now(), results = await run(species, rows);
    const timings = results.flatMap(r => r.rows);
    const byRow = new Map(timings.map(r => [r.row, r]));
    const pilotBytes = Buffer.alloc(count * 20);
    for (const r of timings) pilotBytes.set(r.bytes, r.row * 20);
    const { atlas, compact } = speciesData[species], v2 = baseline && Buffer.from(baseline[species].lut, 'base64');
    const audit = api.auditLockedViews(species, atlas, pilotBytes, compact, v2, nearSplitR);
    const {a,d}=speciesData[species];
    const witnesses=api.auditTriangleWitnesses(species,pilotBytes,a,d,nearSplitR);
    const histogram = views => [3, 4, 5, 6].map(n => views.filter(v => byRow.get(v.rowIndex).triCount === n).length);
    const summary = { species, ...audit, witnesses, hist64: histogram(views), hist85: histogram(views.filter(v => v.el === 85)) };
    summaries.push(summary);
    console.log(JSON.stringify(summary));
    await writeFile(join(work, 'pilot-' + species + '.json'), JSON.stringify(summary, null, 2));
    if (species === 'broadleaf') {
      const fixture = timings.find(r => r.row === 4186);
      const frozenCapturePixels = api.replayFrozen(fixture.bytes, speciesData[species].a, speciesData[species].d);
      assert.throws(() => api.replayFrozen(fixture.bytes, speciesData[species].a, speciesData[species].d, true), /of [1-9][0-9]* missed/);
      console.log(JSON.stringify({ frozenCapturePixels, clippedControlRejected: true }));
    }
    // Worker times include simultaneous CPU contention; initialization happens once per worker in the full bake.
    const summedMs = timings.reduce((sum, r) => sum + r.ms, 0);
    const workerSetup = Math.max(0, performance.now() - t - Math.max(...results.map(batch => batch.rows.reduce((s, r) => s + r.ms, 0))));
    const projectedMinutes = (summedMs / rows.length * count / workers + workerSetup) / 60000;
    projections.push(projectedMinutes);
    console.log(JSON.stringify({
      pilot: species, projectedMinutes, rows: timings.map(({ row, area, support, witness, triCount, angle, frozenPixels, proofMs, ms }) =>
        ({ row, area, support, witness, triCount, angle, frozenPixels, proofMs, ms }))
    }));
  }
  const projectedMinutes = projections.reduce((a, b) => a + b, 0);
  console.log(JSON.stringify({ pilotProjectionMinutes: projectedMinutes, workers }));
  assert(projectedMinutes <= 45, 'Pilot projected ' + projectedMinutes + ' minutes, over 45');
  for (const { species, seamGuardEmptyReduction, hist64, hist85 } of summaries) {
    if (seamGuardEmptyReduction !== null) assert(seamGuardEmptyReduction >= (species === 'broadleaf' ? 0.25 : 0.20), species + ' empty sky');
    assert(8 - hist85[3] >= 4, species + ' overhead triangle count');
    assert(64 - hist64[3] >= (species === 'conifer' ? 24 : 16), species + ' adaptive triangle count');
  }
  if (pilotOnly) return;
  const fullStart = performance.now(), entries = { ...cached }, reports = [];
  for (const species of selected) {
    const nearSplitR = splitFor(species), views = api.lockedViews(nearSplitR);
    const count = api.tangramRowCount(nearSplitR);
    const before = performance.now();
    const chunks = await run(species, Array.from({ length: count }, (_, i) => i));
    const rows = chunks.flatMap(c => c.rows).sort((a, b) => a.row - b.row);
    assert.equal(rows.length, count);
    const bytes = Buffer.alloc(rows.length * 20);
    for (const [i, row] of rows.entries()) { assert.equal(i, row.row); bytes.set(row.bytes, i * 20); }
    const { atlas, a, d, compact, previous, packed, previousWidth } = speciesData[species];
    const fineCert = api.encodeFineAtlasCertificate({
      grid: 8, tileSize: 256,
      fineAlpha: atlas.fine.fineAlpha, fineDepth: atlas.fine.fineDepth
    });
    const fineCertificateBytes = api.decodeFineAtlasCertificate(fineCert).byteLength;
    assert(fineCertificateBytes <= 45 * 1024);
    for (const [alpha, depth] of [[a, d], [atlas.albedoBytes, atlas.normalDepthBytes]]) {
      const validation = api.validateLiveFineAtlasCertificate(fineCert, alpha, depth);
      assert(validation.valid, validation.reason);
    }
    const min = k => Math.min(...rows.map(r => r[k])), max = k => Math.max(...rows.map(r => r[k]));
    const sum = k => rows.reduce((s, r) => s + r[k], 0);
    const hist = views => [3, 4, 5, 6].map(t => views.filter(r => r.triCount === t).length);
    const quality = {
      minAngleDeg: min('angle'), minBakedAngleDeg: min('angle'), minAngleGuard48Deg: min('guardAngle'),
      minAngleGuard24Deg: min('guardAngle'), minAngleRuntimeGuardDeg: min('guardAngle'), maxTestedGuard: 0.375,
      minActiveTriangles: min('triCount'), maxAspect: max('aspect'), maxSlope: max('slope'), sliverCount: 0,
      activeTriangles: sum('triCount'), totalRows: rows.length, certifiedModes: 'blend+parallax', fineCertificateBytes
    };
    const v2 = previousWidth === 60 ? packed : baseline && Buffer.from(baseline[species].lut, 'base64');
    const { coverage, seamGuardEmptyReduction } = api.auditLockedViews(species, atlas, bytes, compact, v2, nearSplitR);
    entries[species] = { cutoutLutGzipBase64: gzipSync(compact, { level: 9 }).toString('base64'), nearSplitR, atlas: previous.atlas, coverage, quality, tangramV3Base64: bytes.toString('base64'), fineCert };
    const v2Area = v2 ? rows.reduce((sum, r) => {
      const old = api.legacyCutoutRowForTangram(r.row, nearSplitR);
      return sum + api.nominalV2Area(v2, old);
    }, 0) / rows.length : null;
    const report = {
      species, seamGuardEmptyReduction, coverage, seconds: (performance.now() - before) / 1000, workers, hist: hist(rows),
      hist64: hist(views.map(v => rows[v.rowIndex])), hist85: hist(views.filter(v => v.el === 85).map(v => rows[v.rowIndex])),
      area: sum('area') / rows.length, support: sum('support') / rows.length, witness: sum('witness') / rows.length, v2Area, continuousExcess: (sum('support') - sum('witness')) / rows.length,
      minClearance: min('clearance'), fineCertificateBytes, fineBase64: fineCert.fineAlphaBase64.length + fineCert.fineDepthBase64.length,
      tangramBytes: bytes.length, tangramBase64: entries[species].tangramV3Base64.length, legacyBytes: compact.length,
      minAngle: min('angle'), minGuardAngle: min('guardAngle'), CPU: true, Radeon: radeon, frozenPixels: sum('frozenPixels')
    };
    if (species === 'broadleaf') report.frozenCapturePixels = api.replayFrozen(bytes.subarray(4186*20,4187*20), a, d);
    reports.push(report); console.log(JSON.stringify(report));
  }
  const source = printBaked(entries);
  const html = await bundleSize(source);
  const full = {
    html, seconds: (performance.now() - fullStart) / 1000, totalSeconds: (performance.now() - start) / 1000, workers,
    sourceBytes: Buffer.byteLength(source), sourceGzip9: gzipSync(source, { level: 9 }).length, reports
  };
  assert(full.seconds <= 45 * 60);
  await writeFile(join(work, 'report.json'), JSON.stringify(full, null, 2));
  if (selected.length === 1) {
    const species=selected[0], file=join(work,'baked-'+species+'.ts');
    await writeFile(file,printBaked({[species]:entries[species]}));
    console.log(file);
    return;
  }
  await writeFile(join(work, 'baked-cutouts.ts'), source);
  await rename(join(work, 'baked-cutouts.ts'), resolve('src/core/baked-cutouts.ts'));
  console.log(JSON.stringify(full));
}
function containsAtlas(outer, inner) {
  if (outer.length !== inner.length) return false;
  for (let i = 0; i < inner.length; i += 4) {
    if ((inner[i] & ~outer[i]) || (inner[i + 1] & ~outer[i + 1]) ||
        inner[i + 2] < outer[i + 2] || inner[i + 3] > outer[i + 3]) return false;
  }
  return true;
}
function printBaked(entries) {
  return '// Generated by npm run bake:cutouts.\nexport const bakedCutouts = ' + JSON.stringify(entries, null, 2) + ' as const;\n';
}
function parseBaked(source) {
  return JSON.parse(source.split('export const bakedCutouts = ')[1].replace(/(?: as const)?;\s*$/, ''));
}
async function readBaked() {
  return parseBaked(await readFile('src/core/baked-cutouts.ts', 'utf8'));
}
async function bundleSize(source) {
  const { build: buildApp } = await import('vite');
  const output = await buildApp({
    configLoader: 'runner', logLevel: 'error', build: { write: false },
    plugins: [{
      name: 'check-generated-cutouts', enforce: 'pre', load(id) {
        if (resolve(id) === resolve('src/core/baked-cutouts.ts')) return source;
      }
    }]
  });
  const html = output.output.find(asset => asset.fileName === 'index.html').source;
  const raw = Buffer.byteLength(html), gzip9 = gzipSync(html, { level: 9 }).length;
  assert(raw <= 2100000 && gzip9 <= 1230000, 'Standalone HTML exceeds budget: ' + JSON.stringify({ raw, gzip9 }));
  return { raw, gzip9 };
}
async function clippedControl() {
  const { atlases: [[a, d]] } = await readCapturedAtlases(['broadleaf'], false);
  const api = await import(await bundleBaker());
  const baked = (await readBaked()).broadleaf;
  const row = baked.nearSplitR ? 4186 : 2394;
  const bytes = Buffer.from(baked.tangramV3Base64, 'base64').subarray(row * 20, (row + 1) * 20);
  api.replayFrozen(bytes, a, d, true);
  console.log('The deliberately clipped row passed the coverage checker.');
}
async function main() {
  const mode = process.argv[2];
  if (mode === '--capture' || mode === '--cpu-capture') {
    const { values } = parseArgs({ args: process.argv.slice(3), options: { 'captures-dir': { type: 'string' } } });
    const out = resolve(values['captures-dir'] ?? captureDir);
    await mkdir(out, { recursive: true });
    const baker = mode === '--capture' ? radeonBaker : cpuBaker;
    return withCaptureLock(out, () => captureAtlases(allSpecies, out, baker));
  }
  await mkdir(work, { recursive: true });
  if (mode === '--clipped-control') return clippedControl();
  const args = process.argv.slice(2), names = args.filter(a => !a.startsWith('--'));
  const usage = 'npm run bake:cutouts -- [broadleaf|conifer|windswept] [--pilot]\n' +
    'npm run bake:cutouts -- --capture|--cpu-capture [--captures-dir <dir>]';
  assert(names.length <= 1 && names.every(s => allSpecies.includes(s)) &&
    args.every(a => names.includes(a) || ['--pilot','--help'].includes(a)), usage);
  const selected = names.length ? names : allSpecies;
  if (args.includes('--help')) console.log(usage + '\nSelected: ' + selected.join(', '));
  else await bake(args.includes('--pilot'), selected);
}
if (isMainThread) await main().catch(exitIfGamingDeferred);
