import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { mkdirSync, mkdtempSync, copyFileSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { parseArgs } from 'node:util';
import { calibrationRef, radeonD3D11, sourceAt, species as speciesNames } from './check-cutouts.mjs';

const shipped = {
  broadleaf: {
    incumbentRef: 'a3d77e3fe55ad85125e73bdd5a126d45a0d29d41',
    expectedLutSha256: '83c5d2f785d3f4f16512bdbb68eefbf63e4f04bcdaaa76e866e09ffd03c291c8',
  },
  conifer: {
    incumbentRef: '6ccbd46989ab77a4db18f1da1edbb8160132859f',
    expectedLutSha256: '411096d07c3b77e53c9d22e60a8a8cb2ebb083382a4524cb06acabc679f6cc48',
  },
  windswept: {
    incumbentRef: '6ccbd46989ab77a4db18f1da1edbb8160132859f',
    expectedLutSha256: '76660229c8e24775d4f53396198e05693d124ed6add43b97e826c2bad88a6331',
  },
};
const defaultOut = '.agent-work/tangram-v3/colab-job/v3-all-species-job.tar.gz';
const usage = `Usage: node scripts/package-broadleaf-colab.mjs --captures-dir <dir> --calibration-json <path> [--out <tar.gz>] [--incumbent-ref <ref>]

From a full Git checkout on Windows with Radeon, Chrome, Node 22+ and tar:
  npm ci
  git -c core.autocrlf=false worktree add --detach .agent-work/colab-v2 cfab589f5528aeb2edd02278c5e2fbc5dc22ad3a
  npm --prefix .agent-work/colab-v2 ci
  npm --prefix .agent-work/colab-v2 run build
  node scripts/bake-cutouts.mjs --capture --captures-dir .agent-work/colab-captures
  node scripts/check-cutouts.mjs locked-calibration .agent-work/colab-v2/dist/index.html .agent-work/colab-captures/calibrated-locked.json
  node scripts/package-broadleaf-colab.mjs --captures-dir .agent-work/colab-captures --calibration-json .agent-work/colab-captures/calibrated-locked.json --out ${defaultOut}

The saved atlas and calibration files can also be passed from another machine.
--out defaults to ${defaultOut}.
--incumbent-ref starts a new optimization pass without the shipped LUT hash check.
For the recorded Broadleaf trunk exception, pass --allow-trunk-bound to bake-colab.mjs and to the importer.`;
const { values } = parseArgs({ options: {
  'captures-dir': { type: 'string' }, 'calibration-json': { type: 'string' }, out: { type: 'string' },
  'incumbent-ref': { type: 'string' }, help: { type: 'boolean', short: 'h' },
} });
if (values.help) { console.log(usage); process.exit(0); }
const capturesDir = values['captures-dir'], calibrationJson = values['calibration-json'];
const captureNames = speciesNames.flatMap(species => ['alpha', 'depth'].map(channel => `${species}-${channel}.gz`));
const missing = [
  ...(capturesDir ? captureNames.map(name => join(capturesDir, name)) : []),
  ...(calibrationJson ? [calibrationJson] : []),
].filter(file => !statSync(file, { throwIfNoEntry: false })?.isFile());
if (!capturesDir || !calibrationJson || missing.length) {
  console.error((missing.length ? `Missing input files: ${missing.join(', ')}` : 'Pass both capture and calibration paths.') + '\n' + usage);
  process.exit(1);
}

function baked(revision) {
  return JSON.parse(sourceAt(revision, 'src/core/baked-cutouts.ts').split('export const bakedCutouts = ')[1].replace(/ as const;\s*$/, ''));
}
const capture = JSON.parse(readFileSync(calibrationJson, 'utf8'));
assert.match(capture.rendererLabel, radeonD3D11);
assert.equal(capture.samples, 4);
if (capture.calibrationRef) assert.equal(capture.calibrationRef, calibrationRef);
const calibrated = baked(calibrationRef);
const override = values['incumbent-ref'] && execFileSync('git',
  ['rev-parse', '--verify', '--end-of-options', values['incumbent-ref'] + '^{commit}'],
  { encoding: 'utf8', windowsHide: true }).trim();
const bundle = resolve(values.out ?? defaultOut);
const stage = mkdtempSync(join(tmpdir(), 'tangram-colab-'));
const files = ['bake-colab.mjs', 'apply-broadleaf-result.mjs', 'broadleaf-trunk-gate.mjs', ...captureNames];
for (const name of files.slice(1, 3)) copyFileSync(join('scripts', name), join(stage, name));
for (const name of captureNames) copyFileSync(join(capturesDir, name), join(stage, name));
for (const species of speciesNames) {
  const { incumbentRef, expectedLutSha256 } = override ? { incumbentRef: override } : shipped[species];
  const reference = capture.results.find(r => r.species === species);
  assert.equal(reference?.views.candidate.length, 64, `Expected 64 locked views for ${species}`);
  const input = species + '-input.json';
  files.push(input);
  writeFileSync(join(stage, input), JSON.stringify({ incumbentRef, expectedLutSha256, previous: baked(incumbentRef)[species],
    calibration: { tangramV3Base64: calibrated[species].tangramV3Base64 }, reference }));
}
const bundleOptions = { bundle: true, platform: 'node', target: 'node20', format: 'esm', minify: true, legalComments: 'inline' };
await build({ ...bundleOptions, entryPoints: ['scripts/bake-broadleaf-colab.mjs'], outfile: join(stage, 'bake-colab.mjs') });
if (!override) {
  // Broadleaf shipped before the fitter used for Conifer and Windswept.
  const name = 'shipped-broadleaf-fitter.mjs';
  await build({ ...bundleOptions, outfile: join(stage, name),
    stdin: { contents: "export { continuousWorker } from './scripts/cutout-baker.ts'", resolveDir: process.cwd() },
    plugins: [{ name: 'shipped-broadleaf-fitter', setup(builder) {
      builder.onLoad({ filter: /[\\/](cutout-baker|adaptive-fit)\.ts$/ }, ({ path }) => ({
        contents: sourceAt(shipped.broadleaf.incumbentRef, 'scripts/' + basename(path)),
        loader: 'ts', resolveDir: dirname(path),
      }));
    } }],
  });
  files.push(name);
}
mkdirSync(dirname(bundle), { recursive: true });
execFileSync('tar', ['-czf', bundle, ...files], { cwd: stage, windowsHide: true });
console.log(JSON.stringify({ bundle, bytes: statSync(bundle).size }));
