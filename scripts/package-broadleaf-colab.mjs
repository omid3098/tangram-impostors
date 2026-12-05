import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { mkdirSync, copyFileSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
const base = resolve('.agent-work/tangram-v3'), dir = join(base, 'colab-job');
mkdirSync(dir, { recursive: true });
const inputs = JSON.parse(readFileSync('src/core/baked-cutouts.ts', 'utf8').split('export const bakedCutouts = ')[1].replace(/ as const;\s*$/, ''));
const capture = JSON.parse(readFileSync(join(base, 'tmp-gpu-opt/calibrated-locked.json')));
assert.match(capture.rendererLabel, /Radeon.*Direct3D11/);
assert.equal(capture.samples, 4);
const reference = capture.results.find(r => r.species === 'broadleaf');
assert.equal(reference.views.candidate.length, 64);
assert(!inputs.broadleaf.nearSplitR, 'Build this projection bundle against the recorded two-tier Broadleaf');
writeFileSync(join(dir, 'broadleaf-input.json'), JSON.stringify({ previous: inputs.broadleaf, reference }));
const files = ['broadleaf-input.json'];
for (const channel of ['alpha', 'depth']) {
  const name = 'broadleaf-' + channel + '.gz';
  files.push(name); copyFileSync(join(base, 'tmp-s5', name), join(dir, name));
}
for (const name of ['bake-broadleaf-colab.mjs', 'holdout-broadleaf-colab.mjs']) {
  await build({ entryPoints: ['scripts/' + name], bundle: true, platform: 'node', target: 'node20', format: 'esm',
    minify: true, legalComments: 'inline', outfile: join(dir, name) });
  files.push(name);
}
copyFileSync('scripts/apply-broadleaf-result.mjs', join(dir, 'apply-broadleaf-result.mjs'));
execFileSync('tar', ['-czf', 'broadleaf-job.tar.gz', ...files], { cwd: dir, windowsHide: true });
copyFileSync(join(dir, 'broadleaf-job.tar.gz'), join(dir, 'broadleaf-bake.tar.gz'));
console.log(JSON.stringify({ bundle: join(dir, 'broadleaf-job.tar.gz'), bytes: statSync(join(dir, 'broadleaf-job.tar.gz')).size }));
