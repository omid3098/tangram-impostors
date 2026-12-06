import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { mkdirSync, copyFileSync, readFileSync, writeFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
const base = resolve('.agent-work/tangram-v3'), dir = join(base, 'colab-job');
const stage = join(dir,'v3-all-species');
mkdirSync(stage, { recursive: true });
function baked(revision) {
  const text = execFileSync('git',['show',revision+':src/core/baked-cutouts.ts'],{encoding:'utf8',windowsHide:true,maxBuffer:8<<20});
  return JSON.parse(text.split('export const bakedCutouts = ')[1].replace(/ as const;\s*$/,''));
}
const previous = baked('HEAD'), calibrated = baked('aa9ec68');
const capture = JSON.parse(readFileSync(join(base, 'tmp-gpu-opt/calibrated-locked.json')));
assert.match(capture.rendererLabel, /Radeon.*Direct3D11/);
assert.equal(capture.samples, 4);
const files = ['bake-colab.mjs','apply-broadleaf-result.mjs'];
copyFileSync('scripts/apply-broadleaf-result.mjs',join(stage,'apply-broadleaf-result.mjs'));
for (const species of ['broadleaf','conifer','windswept']) {
  const reference = capture.results.find(r=>r.species === species);
  assert.equal(reference.views.candidate.length,64);
  const input = species+'-input.json';
  files.push(input);
  writeFileSync(join(stage,input),JSON.stringify({previous:previous[species],
    calibration:{tangramV3Base64:calibrated[species].tangramV3Base64},reference}));
  for (const channel of ['alpha','depth']) {
    const name = species+'-'+channel+'.gz';
    files.push(name);
    copyFileSync(join(base,'tmp-s5',name),join(stage,name));
  }
}
await build({entryPoints:['scripts/bake-broadleaf-colab.mjs'],bundle:true,platform:'node',target:'node20',
  format:'esm',minify:true,legalComments:'inline',outfile:join(stage,'bake-colab.mjs')});
const bundle = join(dir,'v3-all-species-job.tar.gz');
execFileSync('tar',['-czf',bundle,...files],{cwd:stage,windowsHide:true});
console.log(JSON.stringify({bundle,bytes:statSync(bundle).size}));
