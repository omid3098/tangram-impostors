import assert from 'node:assert/strict';
import { constants, realpathSync, statSync } from 'node:fs';
import { mkdir, open, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { exitIfGamingDeferred, makeTemp, species, waitForApp, withChrome } from './check-cutouts.mjs';

const elevations = [8, 45, 85];
const methods = ['tangram6', 'tangramLod'];
const order = ['baseline', 'candidate', 'candidate', 'baseline'];
const { values, positionals: [baseline, candidate, outJsonPath, extra] } = parseArgs({
  allowPositionals: true,
  options: {
    focus: { type: 'string' },
    blocks: { type: 'string' },
    samples: { type: 'string' },
    'min-samples': { type: 'string' },
    'allow-smoke': { type: 'boolean' },
  },
});
assert(baseline && candidate && !extra,
  'Usage: node scripts/bench-paired.mjs <baselineHtmlPath> <candidateHtmlPath> [outJsonPath]'
  + ' [--focus broadleaf:45:tangram6 [--blocks 8] [--samples 30 | --min-samples 200] [--allow-smoke]]');
const focus = focusOptions(values);
const files = { baseline: resolve(baseline), candidate: resolve(candidate) };
const inputs = Object.values(files).map(file => [file, statSync(file, { bigint: true })]);
const output = outJsonPath && resolve(outJsonPath);
if (output) assertSeparateOutput();

function assertSeparateOutput(destination = statSync(output, { bigint: true, throwIfNoEntry: false })) {
  const pathKey = file => process.platform === 'win32' ? file.toLowerCase() : file;
  const outputPath = pathKey(output);
  const outputRealPath = destination && pathKey(realpathSync.native(output));
  for (const [file, original] of inputs) {
    const current = statSync(file, { bigint: true });
    const sameFile = destination && [original, current].some(source =>
      source.dev === destination.dev && source.ino === destination.ino);
    assert(outputPath !== pathKey(file) && outputRealPath !== pathKey(realpathSync.native(file)) && !sameFile,
      'The output must not overwrite an input HTML file');
  }
}

function focusOptions(options) {
  if (options.focus === undefined) {
    assert.equal(Object.keys(options).length, 0, 'Use --focus with the focused sampling options');
    return;
  }
  const [name, elevation, method, extra] = options.focus.split(':');
  const elevationDeg = Number(elevation);
  assert(species.includes(name) && elevations.includes(elevationDeg) && methods.includes(method) && extra === undefined,
    '--focus must name a supported species:elevation:method condition');
  function positiveInteger(value, flag) {
    const number = Number(value);
    assert(Number.isSafeInteger(number) && number > 0, `--${flag} must be a positive integer`);
    return number;
  }
  const blocks = positiveInteger(options.blocks ?? 8, 'blocks');
  assert(blocks % 2 === 0, '--blocks must be even to balance ABBA and BAAB');
  const smoke = options['allow-smoke'] ?? false;
  assert(smoke || blocks >= 4, 'Non-smoke bootstrap confidence intervals require --blocks of at least 4 (two per order)');
  const minSamplesPerBuild = positiveInteger(options['min-samples'] ?? (smoke ? 1 : 200), 'min-samples');
  assert(smoke || minSamplesPerBuild >= 200, 'A focused gate needs at least 200 timings per build');
  const samples = positiveInteger(options.samples ?? Math.ceil(minSamplesPerBuild / (2 * blocks)), 'samples');
  const plannedSamplesPerBuild = 2 * blocks * samples;
  assert(Number.isSafeInteger(plannedSamplesPerBuild) && plannedSamplesPerBuild >= minSamplesPerBuild,
    `Schedule must produce at least ${minSamplesPerBuild} timings per build; increase --samples or --blocks`);
  return { species: name, elevationDeg, method, blocks, samples, minSamplesPerBuild, smoke, warmupFrames: 12 };
}

async function benchmark(name) {
  const engine = window.__tangramDebug;
  await engine.setState({ species: name, sceneMode: 'forest', forestElevationDeg: 8, forestMethod: 'tangram6',
    blend: true, parallax: true, wireframe: false, lodColorTint: false, spin: false });
  const canvas = document.querySelector('#viewport-host canvas');
  const gl = canvas.getContext('webgl2');
  if (!gl?.getExtension('EXT_disjoint_timer_query_webgl2')) throw Error('EXT_disjoint_timer_query_webgl2 is unavailable');
  const { rendererLabel, isSoftwareRenderer } = engine.snapshot.forestStats;
  if (!/Direct3D11/i.test(rendererLabel) || isSoftwareRenderer) throw Error(`Expected D3D11 hardware, got ${rendererLabel}`);
  return { canvas: [canvas.width, canvas.height], ...await engine.runBenchmark() };
}

function condition(report, elevationDeg, method, minSamples = 6) {
  const matches = report.rows.filter(row => row.elevationDeg === elevationDeg && row.method === method);
  assert.equal(matches.length, 1, `${report.species} ${elevationDeg}° ${method}`);
  const row = matches[0];
  assert.equal(row.timingKind, 'gpu-query');
  assert(row.sampleCount >= minSamples && row.medianMs > 0 && row.p95Ms >= row.medianMs);
  assert(Number.isFinite(row.medianMs) && Number.isFinite(row.p95Ms));
  assert(Number.isFinite(row.meanShadedPct) && row.meanShadedPct > 0);
  assert(Number.isInteger(row.activeTriangles) && row.activeTriangles > 0);
  return row;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.ceil((sorted.length - 1) / 2)]) / 2;
}

function delta(baseline, candidate) {
  return { ms: candidate - baseline, pct: 100 * (candidate - baseline) / baseline };
}

function environmentFor(result, name, build) {
  const { species, timingKind, treeCount, rendererLabel, isSoftwareRenderer, canvas, blend, parallax, lodThresholdPx, frustumCulled } = result;
  assert.equal(species, name);
  assert.equal(timingKind, 'gpu-query', `${name} ${build} fell back to frame intervals`);
  assert.equal(treeCount, 50_000);
  assert.equal(isSoftwareRenderer, false);
  assert.match(rendererLabel, /Direct3D11/i);
  assert(canvas.every(size => size > 1));
  assert(blend && parallax && frustumCulled);
  return { timingKind, treeCount, rendererLabel, canvas, blend, parallax, lodThresholdPx, frustumCulled };
}

function percentile(sorted, fraction) {
  const position = (sorted.length - 1) * fraction;
  const lower = Math.floor(position);
  return sorted[lower] + (sorted[Math.ceil(position)] - sorted[lower]) * (position - lower);
}

async function sampleConditions(options, focus, percentile) {
  const conditions = focus.method ? [[focus.elevationDeg, focus.method]]
    : [8, 45, 85].flatMap(elevation => ['tangram6', 'tangramLod'].map(method => [elevation, method]));
  const { samples, warmupFrames } = focus;
  const { renderer, species, treeCount, lodThresholdPx, blend, parallax, signal, prepareElevation, prepareMethod, render, onProgress } = options;
  const gl = renderer.getContext();
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  if (!timer) throw Error('Focused benchmark requires EXT_disjoint_timer_query_webgl2');
  const { rendererLabel, isSoftwareRenderer } = window.__tangramDebug.snapshot.forestStats;
  const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));
  const pending = [];
  const rawSamplesMs = [];
  function collect() {
    signal.throwIfAborted();
    if (gl.isContextLost()) throw Error('WebGL context lost during focused benchmark');
    if (gl.getParameter(timer.GPU_DISJOINT_EXT)) throw Error('GPU timer became disjoint during focused benchmark');
    while (pending.length && gl.getQueryParameter(pending[0], gl.QUERY_RESULT_AVAILABLE)) {
      const query = pending[0];
      const ms = Number(gl.getQueryParameter(query, gl.QUERY_RESULT)) / 1e6;
      gl.deleteQuery(query);
      pending.shift();
      if (!Number.isFinite(ms) || ms <= 0) throw Error(`Invalid GPU timer sample: ${ms} ms`);
      rawSamplesMs.push(ms);
    }
  }
  async function waitForQueue(limit) {
    const deadline = performance.now() + 5000;
    while (pending.length > limit) {
      if (performance.now() > deadline) throw Error('GPU timer queries did not complete');
      await nextFrame();
      collect();
    }
  }
  const rows = [];
  try {
    onProgress(0);
    for (const [elevationDeg, method] of conditions) {
      rawSamplesMs.length = 0;
      prepareElevation(elevationDeg);
      const stats = prepareMethod(method);
      await nextFrame();
      for (let frame = 0; frame < warmupFrames + samples; frame++) {
        collect();
        if (pending.length >= 12) await waitForQueue(11);
        if (frame < warmupFrames) {
          render();
        } else {
          const query = gl.createQuery();
          if (!query) throw Error('Could not allocate a GPU timer query');
          pending.push(query);
          gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
          try {
            render();
          } finally {
            gl.endQuery(timer.TIME_ELAPSED_EXT);
          }
        }
        await nextFrame();
      }
      collect();
      await waitForQueue(0);
      collect();
      if (rawSamplesMs.length !== samples) throw Error(`Expected ${samples} GPU timings; collected ${rawSamplesMs.length}`);
      const sorted = [...rawSamplesMs].sort((a, b) => a - b);
      rows.push({
        ...stats, method, elevationDeg, timingKind: 'gpu-query', rawSamplesMs: [...rawSamplesMs], sampleCount: sorted.length,
        medianMs: percentile(sorted, 0.5), p95Ms: percentile(sorted, 0.95),
      });
      onProgress(rows.length / conditions.length);
    }
    signal.throwIfAborted();
    return { species, treeCount, lodThresholdPx, blend, parallax, frustumCulled: true, rendererLabel, isSoftwareRenderer,
      timingKind: 'gpu-query', rows };
  } finally {
    for (const query of pending) gl.deleteQuery(query);
  }
}

async function instrumentBundle(file, destination, focus) {
  const html = await readFile(file, 'utf8');
  // shortcut: matches the current minified call site, update after verifying any changed production callbacks.
  const entry = new RegExp([
    String.raw`(?<prefix>\.then\(\(\)=>)(?<runner>[\w$]+)(?=\(\{renderer:[^{}]+,signal:[\w$]+\.signal,`,
    String.raw`prepareElevation\((?<elevation>[\w$]+)\)\{[\w$]+\((?<camera>[\w$]+)\.position,\k<elevation>\),`,
    String.raw`\k<camera>\.lookAt\(0,0,0\),[\w$]+\(\k<camera>\)\},`,
    String.raw`prepareMethod:(?<method>[\w$]+)=>[\w$]+\(\k<method>,!1\),render:\(\)=>[\w$]+\(\k<camera>\),onProgress\()`,
  ].join(''), 'g');
  const calls = [...html.matchAll(entry)];
  const runners = [...html.matchAll(/async function ([\w$]+)\(([\w$]+)\)\{const\{renderer:[^{}]+,signal:[\w$]+\}=\2;[^{]*?\.getExtension\("EXT_disjoint_timer_query_webgl2"\)/g)];
  assert(calls.length === 1 && runners.length === 1 && calls[0].groups.runner === runners[0][1],
    `Could not verify the production forest benchmark runner and callbacks in ${file}`);
  const { index, groups: { prefix, runner } } = calls[0];
  const start = index + prefix.length;
  const replacement = `(options=>(${sampleConditions})(options,${JSON.stringify(focus)},${percentile}))`;
  await writeFile(destination, html.slice(0, start) + replacement + html.slice(start + runner.length), { flag: 'wx' });
}

const deltaFields = ['medianDelta', 'p95Delta'];

function compareSamples(runs) {
  function stats(build) {
    const sorted = runs.filter(run => run.build === build).flatMap(run => run.rawSamplesMs).sort((a, b) => a - b);
    assert(sorted.length > 0, `Missing ${build} timings`);
    return { sampleCount: sorted.length, medianMs: percentile(sorted, 0.5), p95Ms: percentile(sorted, 0.95) };
  }
  const baseline = stats('baseline');
  const candidate = stats('candidate');
  return {
    baseline, candidate, medianDelta: delta(baseline.medianMs, candidate.medianMs),
    p95Delta: delta(baseline.p95Ms, candidate.p95Ms),
  };
}

function focusedEstimates(blocks) {
  const blockPaired = Object.fromEntries(deltaFields.map(field => [field, {
    ms: median(blocks.map(block => block[field].ms)),
    pct: median(blocks.map(block => block[field].pct)),
  }]));
  return { pooled: compareSamples(blocks.flatMap(block => block.runs)), blockPaired };
}

function focusedSummary(blocks, smoke = false) {
  // Sample whole blocks with replacement inside each order, retaining the original balance.
  const strata = ['ABBA', 'BAAB'].map(pattern => blocks.filter(block => block.pattern === pattern));
  assert(smoke || (strata[0].length >= 2 && strata[0].length === strata[1].length),
    'Bootstrap confidence intervals require at least two blocks per order, balanced between ABBA and BAAB');
  const summary = focusedEstimates(blocks);
  const seed = 0x7f4a7c15;
  const replicates = 2000;
  let state = seed;
  const resampled = Array.from({ length: replicates }, () => focusedEstimates(strata.flatMap(group => group.map(() => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return group[Math.floor(state / 0x100000000 * group.length)];
  }))));
  for (const [mode, estimates] of Object.entries(summary)) {
    for (const field of deltaFields) {
      for (const [unit, interval] of [['ms', 'ci95Ms'], ['pct', 'ci95Pct']]) {
        const sorted = resampled.map(result => result[mode][field][unit]).sort((a, b) => a - b);
        estimates[field][interval] = [percentile(sorted, 0.025), percentile(sorted, 0.975)];
      }
    }
  }
  const pairs = blocks.flatMap(({ runs }) => [runs.slice(0, 2), runs.slice(2, 4)]);
  const orderBreakdown = {
    baselineFirst: compareSamples(pairs.filter(([first]) => first.build === 'baseline').flat()),
    candidateFirst: compareSamples(pairs.filter(([first]) => first.build === 'candidate').flat()),
  };
  return { ...summary, orderBreakdown, bootstrap: { seed, replicates } };
}

async function pairedReport({ navigate, run, errors }, targets, schedule) {
  const conditions = focus ? [[focus.elevationDeg, focus.method]]
    : elevations.flatMap(elevation => methods.map(method => [elevation, method]));
  const measurements = [];
  let environment;
  for (const name of focus ? [focus.species] : species) {
    const tallies = conditions.map(() => []);
    for (let index = 0; index < schedule.blocks; index++) {
      const pattern = index % 2 === 0 ? 'ABBA' : 'BAAB';
      const blockOrder = pattern === 'ABBA' ? order : ['candidate', 'baseline', 'baseline', 'candidate'];
      const passes = [];
      for (const [pass, build] of blockOrder.entries()) {
        console.error(`Measuring ${name}, block ${index + 1}/${schedule.blocks} ${pattern}, pass ${pass + 1}/4 ${build}`);
        await navigate(targets[build], { benchmark: `${name}-${index}-${pass}`, theme: 'dark', lang: 'en' });
        await waitForApp(run);
        const result = await run(`(${benchmark})(${JSON.stringify(name)})`, 120_000);
        const current = environmentFor(result, name, build);
        environment ??= current;
        assert.deepEqual(current, environment, `${name} ${build} changed the benchmark conditions`);
        assert.deepEqual(errors, [], 'Chromium console or page errors');
        passes.push(conditions.map(([elevation, method]) => {
          const row = condition(result, elevation, method, schedule.samples);
          assert.equal(row.rawSamplesMs.length, schedule.samples);
          assert.equal(row.sampleCount, row.rawSamplesMs.length);
          assert(row.rawSamplesMs.every(ms => Number.isFinite(ms) && ms > 0));
          assert(Number.isInteger(row.submittedTriangles) && row.submittedTriangles >= row.activeTriangles);
          assert(Number.isInteger(row.drawCalls) && row.drawCalls > 0);
          return { build, ...row };
        }));
      }
      for (const [c, blocks] of tallies.entries()) {
        const runs = passes.map(pass => pass[c]);
        blocks.push({ pattern, order: blockOrder, runs, ...compareSamples(runs) });
      }
    }
    for (const [c, [elevationDeg, method]] of conditions.entries()) {
      const blocks = tallies[c];
      for (const build of Object.keys(files)) {
        const valid = blocks.reduce((sum, block) => sum + block[build].sampleCount, 0);
        assert(valid >= schedule.minSamplesPerBuild, `Only ${valid} valid ${build} timings for ${name} ${elevationDeg}° ${method}`);
      }
      const summary = focusedSummary(blocks, schedule.smoke);
      const geometry = Object.fromEntries(Object.keys(files).map(build => [build,
        Object.fromEntries(['activeTriangles', 'submittedTriangles', 'drawCalls', 'meanShadedPct'].map(field => [
          field, median(blocks.flatMap(block => block.runs.filter(run => run.build === build).map(run => run[field]))),
        ])),
      ]));
      const gated = !schedule.smoke && elevationDeg !== 85;
      const limitsPct = { median: 5, p95: 10 };
      const upperCiPct = { median: summary.blockPaired.medianDelta.ci95Pct[1], p95: summary.blockPaired.p95Delta.ci95Pct[1] };
      const passed = !gated || upperCiPct.median <= limitsPct.median && upperCiPct.p95 <= limitsPct.p95;
      measurements.push({ species: name, elevationDeg, method, ...summary, geometry, gate: { gated, limitsPct, upperCiPct, passed }, blocks });
    }
  }
  return { files, ...environment, schedule, measurements, passed: measurements.every(item => item.gate.passed) };
}

async function main() {
  const schedule = focus ?? { blocks: 8, samples: 13, minSamplesPerBuild: 200, smoke: false, warmupFrames: 12 };
  const temp = await makeTemp('bench');
  const report = await withChrome(temp, async browser => {
    const targets = Object.fromEntries(Object.keys(files).map(build => [build, join(temp, `${build}.html`)]));
    await Promise.all(Object.keys(files).map(build => instrumentBundle(files[build], targets[build], schedule)));
    return pairedReport(browser, targets, schedule);
  });

  const json = JSON.stringify(report, null, 2);
  if (output) {
    await mkdir(dirname(output), { recursive: true });
    // Verify the opened file before truncating it in case the path changed during the benchmark.
    const handle = await open(output, constants.O_WRONLY | constants.O_CREAT);
    try {
      assertSeparateOutput(await handle.stat({ bigint: true }));
      await handle.truncate(0);
      await handle.writeFile(`${json}\n`);
    } finally {
      await handle.close();
    }
  }
  console.log(json);
  if (!report.passed) process.exitCode = 1;
}

await main().catch(exitIfGamingDeferred);
