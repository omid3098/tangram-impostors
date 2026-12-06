import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { access, mkdir, mkdtemp, readFile, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { gzipSync, gunzipSync } from 'node:zlib';
import { build } from 'esbuild';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
export const species = ['broadleaf', 'conifer', 'windswept'];
export const radeonD3D11 = /Radeon.*Direct3D11/i;
export const swiftShader = /ANGLE.*SwiftShader/i;
export const calibrationRef = 'aa9ec68925c59488536163b90e0bc95b60a8a775';
const work = join(root, '.agent-work', 'tangram-v3');
const dist = join(root, 'dist', 'index.html');
export const baselineHtml = join(work, 'baseline-v2-cfab589.html');

export async function makeTemp(prefix) {
  return mkdtemp(join(tmpdir(), `tangram-${prefix}-`));
}

// Node 22+ on Windows. The separate profile keeps DevTools and settings off the user's Chrome.
export async function withChrome(temp, runTask, driver = 'radeon') {
  const gameCheck = process.env.USERPROFILE && join(process.env.USERPROFILE, '.agents', 'tools', 'gaming.py');
  if (gameCheck && await access(gameCheck).then(() => true, () => false)) {
    try {
      execFileSync('python', [gameCheck, 'check'], { windowsHide: true });
    } catch (error) {
      if (error.status !== 3) throw error;
      throw Object.assign(Error('DEFERRED: League running'), { exitCode: 3 });
    }
  }
  if (typeof temp === 'function') temp = await temp();
  const graphics = driver === 'swiftshader'
    ? ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']
    : ['--use-angle=d3d11'];
  const chrome = spawn(process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe', [
    '--headless=new', '--enable-gpu', ...graphics, '--remote-debugging-port=0',
    '--disable-background-networking', '--disable-extensions', '--no-first-run',
    '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
    `--user-data-dir=${join(temp, 'profile')}`, 'about:blank',
  ], { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] });
  let socket;
  const errors = [];
  const pending = new Map();
  let id = 0;
  function call(method, params = {}, timeout = 30_000) {
    return new Promise((resolve, reject) => {
      const request = ++id;
      const timer = setTimeout(() => {
        pending.delete(request);
        reject(Error(`${method} timed out`));
      }, timeout);
      pending.set(request, { resolve, reject, timer });
      try {
        socket.send(JSON.stringify({ id: request, method, params }));
      } catch (error) {
        pending.delete(request);
        clearTimeout(timer);
        reject(error);
      }
    });
  }
  try {
    const endpoint = await new Promise((resolve, reject) => {
      let stderr = '';
      const timer = setTimeout(() => reject(Error(`Chromium startup timed out: ${stderr}`)), 15_000);
      const fail = error => { clearTimeout(timer); reject(error); };
      chrome.once('error', fail);
      chrome.once('exit', code => fail(Error(`Chromium exited (${code}): ${stderr}`)));
      chrome.stderr.on('data', chunk => {
        stderr = (stderr + chunk).slice(-4096);
        const address = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/)?.[1];
        if (address) { clearTimeout(timer); resolve(address); }
      });
    });
    const response = await fetch(new URL('/json/list', endpoint.replace('ws:', 'http:')), { signal: AbortSignal.timeout(10_000) });
    assert(response.ok, `Chromium /json/list returned ${response.status}`);
    const target = (await response.json()).find(page => page.type === 'page');
    assert(target, 'Chromium did not open a page');
    socket = new WebSocket(target.webSocketDebuggerUrl);
    socket.onmessage = event => {
      const message = JSON.parse(event.data);
      if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
      if (message.method === 'Runtime.consoleAPICalled' && message.params.type === 'error') errors.push(message.params.args);
      const request = pending.get(message.id);
      if (request) {
        pending.delete(message.id);
        clearTimeout(request.timer);
        if (message.error) request.reject(Error(message.error.message));
        else request.resolve(message.result);
      }
    };
    const rejectPending = () => {
      for (const request of pending.values()) {
        clearTimeout(request.timer);
        request.reject(Error('Chromium debugging socket disconnected'));
      }
      pending.clear();
    };
    socket.addEventListener('close', rejectPending);
    socket.addEventListener('error', rejectPending);
    await once(socket, 'open', { signal: AbortSignal.timeout(10_000) });
    await call('Page.enable');
    await call('Runtime.enable');

    const run = async (expression, timeout = 30_000) => {
      const result = await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, timeout);
      assert(!result.exceptionDetails, JSON.stringify(result.exceptionDetails));
      return result.result.value;
    };
    const navigate = async (file, query = {}, hash = '') => {
      const url = pathToFileURL(file);
      url.search = new URLSearchParams(query);
      url.hash = hash;
      const navigation = await call('Page.navigate', { url: url.href });
      assert(!navigation.errorText, navigation.errorText);
      // Wait for this URL and its document, including when a capture changes only the hash.
      await run(`new Promise((resolve, reject) => {
        const deadline = performance.now() + 20000;
        function ready() {
          if (location.href === ${JSON.stringify(url.href)} && document.readyState === 'complete') resolve();
          else if (performance.now() > deadline) reject(Error('Document did not load: ' + location.href));
          else requestAnimationFrame(ready);
        }
        ready();
      })`);
    };
    const viewport = (width = 1440, height = 900, mobile = false, deviceScaleFactor = 1) =>
      call('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor, mobile });
    await viewport();
    const result = await runTask({ call, run, navigate, viewport, errors });
    assert.deepEqual(errors, [], 'Chromium console or page errors');
    return result;
  } finally {
    if (socket?.readyState === WebSocket.OPEN) await call('Browser.close', {}, 3000).catch(() => {});
    socket?.close();
    if (chrome.exitCode === null) chrome.kill();
  }
}

export function waitForApp(run) {
  return run(`new Promise((resolve, reject) => {
    const deadline = performance.now() + 20000;
    function ready() {
      if (window.__tangramDebug && document.querySelector('#viewport-host canvas')) resolve();
      else if (performance.now() > deadline) reject(Error('Viewport did not mount'));
      else requestAnimationFrame(ready);
    }
    ready();
  })`);
}

function verifyGpu(report, renderer = radeonD3D11) {
  assert.match(report.rendererLabel, renderer);
  assert.equal(report.samples, 4);
}

function verifyForest(report) {
  verifyGpu(report);
  assert.equal(report.radiusPx, 0.405);
  assert.equal(report.certified.length, 700);
  assert.deepEqual([...new Set(report.certified.map(item => item.species))].sort(), species);
  for (const [id, row] of [['frozen-near', 4186], ['frozen-row-2394', 2394]]) {
    const frozen = report.certified.filter(item => item.id === id);
    assert.deepEqual(frozen.map(item => [item.instanced, item.row]), [[false, row], [true, row]]);
  }
  for (const result of [...report.certified, ...report.fallback, ...report.controls]) {
    assert(result.samples > 0 && result.missingSamples === 0, JSON.stringify(result));
    assert(result.fallbackActive ? result.activeTriangles === 2 : [3, 4, 5, 6].includes(result.activeTriangles));
  }
  for (const item of report.certified) assert.equal(item.fallbackActive, false);
  assert.equal(report.fallback.length, species.length * 7 * 2);
  for (const item of report.fallback) assert.equal(item.fallbackActive, item.expected);
  for (const control of report.controls) {
    assert.equal(control.identicalCardSamples, 0);
    assert(control.clippedSamples > 0);
    assert(Object.values(control.legacyMissing).every(count => count === 0), JSON.stringify(control));
  }
}

function verifyHorizon(report) {
  verifyGpu(report);
  assert(report.testedPairs > 1500 && report.inactiveSlots > 0 && report.minAngle >= 15 && report.maxUvError <= 1e-5);
  assert.equal(report.poleCasesPerSpecies, 56);
  assert.deepEqual(report.timings.map(item => item.species), species);
  for (const item of report.timings) {
    assert.equal(item.poleCases, 56);
    assert.equal(item.tangramRows, item.nearSplitR === undefined ? 3360 : 4928);
    assert.equal(item.validTangramRows, item.tangramRows);
    assert.equal(item.legacyRows, 896);
    assert.equal(item.validLegacyRows, 896);
    assert(item.minBakedAngle >= 18, JSON.stringify(item));
  }
  assert.deepEqual(report.failures, []);
}

const htmlScript = source => '<script>' + source.replace(/<\/script/gi, '<\\/script') + '</script>';

export function sourceAt(revision, file) {
  return execFileSync('git', ['show', '--end-of-options', `${revision}:${file}`],
    { cwd: root, encoding: 'utf8', windowsHide: true, maxBuffer: 8 << 20 });
}

export async function auditPages(temp, baseline, calibration = false) {
  const plugins = calibration ? [{ name: 'locked-calibration', setup(builder) {
    const contents = sourceAt(calibrationRef, 'src/core/baked-cutouts.ts');
    builder.onLoad({ filter: /baked-cutouts\.ts$/ }, () => ({ contents, loader: 'ts' }));
  } }] : [];
  const bundle = await build({ entryPoints: [join(root, 'scripts', 'forest-msaa-page.ts')],
    bundle: true, minify: true, format: 'iife', write: false, plugins });
  const script = htmlScript(bundle.outputFiles[0].text);
  const candidate = join(temp, 'forest-v3.html');
  await writeFile(candidate, '<!doctype html><meta charset=utf-8>' + script);
  if (!baseline) return { candidate };
  const raw = await readFile(baseline);
  assert.equal(createHash('sha256').update(raw).digest('hex'),
    '151f06aac4ca8ae64818576ad0abb992ba492237d08cc50bf744761650d3f7ea', 'Expected the frozen v2 baseline HTML');
  const html = raw.toString('utf8');
  // Expose the archived module's own shader/atlas factories. Skip its UI bootstrap to
  // keep its renderer from competing with the audit. The hash pins the local identifiers.
  const start = html.indexOf('const Cl=document.querySelector("#app"),AP=Cl.querySelector("#viewport-host");');
  const end = html.indexOf('</script>', start);
  assert(start > 0 && end > start, 'The frozen baseline module could not be instrumented');
  const expose = 'window.tangramV2={buildTreeAsset:FA,createCard2Geometry:x1,createImpostorMaterial:Go,'
    + 'createImpostorUniforms:F1,createImpostorWireframe:W1,createTangram6Geometry:V1};';
  const archived = join(temp, 'forest-v2.html');
  await writeFile(archived, html.slice(0, start) + expose + html.slice(end) + script);
  return { candidate, baseline: archived };
}

function compareLocked(baseline, candidate) {
  verifyGpu(baseline);
  verifyGpu(candidate);
  assert.equal(baseline.rendererLabel, candidate.rendererLabel);
  assert.equal(baseline.revision, 'v2-cfab589');
  assert.equal(candidate.revision, 'v3');
  assert.deepEqual(baseline.markedPose, candidate.markedPose);
  const results = [];
  const failures = [];
  const sum = (views, key) => views.reduce((total, view) => total + view[key], 0);
  const reduction = (before, after) => {
    assert(before > 0, 'Reference measurement must contain empty samples');
    return 100 * (before - after) / before;
  };
  function match(a, b) {
    assert.equal(a.id, b.id);
    assert(a.samples > 0 && a.samples === b.samples, `Reference coverage count changed on ${a.id}`);
    assert.equal(a.hash, b.hash, `Resolved reference alpha changed on ${a.id}`);
    assert(!a.fallbackActive && !b.fallbackActive, `Locked view ${a.id} used fallback`);
    assert.equal(b.missingSamples, 0, `Locked view ${a.id} clipped reference samples`);
  }
  for (const [i, name] of species.entries()) {
    const a = baseline.results[i], b = candidate.results[i];
    assert.equal(a.species, name);
    assert.equal(b.species, name);
    assert.equal(a.views.length, 64);
    assert.equal(b.views.length, 64);
    a.views.forEach((v, j) => match(v, b.views[j]));
    const summarize = views => {
      const high = views.filter(view => view.elevation === 85);
      assert.equal(high.length, 8);
      const count = (list, active) => list.filter(view => view.activeTriangles === active).length;
      return {
        emptySamples: sum(views, 'emptySamples'), unionSamples: sum(views, 'unionSamples'),
        summedPrimitiveAreaUv: sum(views, 'summedPrimitiveAreaUv'),
        active: Object.fromEntries([3, 4, 5, 6].map(n => [n, count(views, n)])),
        activeAt85: Object.fromEntries([3, 4, 5, 6].map(n => [n, count(high, n)])),
        under6: views.filter(view => view.activeTriangles < 6).length,
        under6At85: high.filter(view => view.activeTriangles < 6).length,
      };
    };
    const before = summarize(a.views), after = summarize(b.views);
    assert.equal(Object.values(after.active).reduce((x, y) => x + y, 0), 64);
    const emptyReductionPct = reduction(before.emptySamples, after.emptySamples);
    const requiredPct = name === 'broadleaf' ? 25 : 20;
    const minUnder6 = name === 'conifer' ? 24 : 16;
    if (emptyReductionPct < requiredPct) failures.push(`${name} empty sample reduction ${emptyReductionPct.toFixed(2)}% < ${requiredPct}%`);
    if (after.under6 < minUnder6 || after.under6At85 < 4 || name === 'conifer' && after.active[3] + after.active[4] < 1) {
      failures.push(`${name} missed the adaptive triangle-count gate`);
    }
    const result = { species: name, before, after, emptyReductionPct, requiredPct, views: { baseline: a.views, candidate: b.views } };
    if (name === 'broadleaf') {
      match(a.marked, b.marked);
      const regions = a.marked.regions.map(({ name, emptySamples }, j) => {
        const updated = b.marked.regions[j];
        assert.equal(updated.name, name);
        const emptyReductionPct = reduction(emptySamples, updated.emptySamples);
        if (emptyReductionPct < 15) failures.push(`${name} marked region reduction ${emptyReductionPct.toFixed(2)}% < 15%`);
        return { name, baselineEmptySamples: emptySamples, candidateEmptySamples: updated.emptySamples, emptyReductionPct };
      });
      assert.deepEqual(regions.map(region => region.name), ['trunk', 'lower-crown']);
      result.marked = { pose: candidate.markedPose, baseline: a.marked, candidate: b.marked, regions };
    }
    results.push(result);
  }
  return { rendererLabel: candidate.rendererLabel, samples: candidate.samples, results, failures };
}

async function fallbackSmoke() {
  const engine = window.__tangramDebug;
  const canvas = document.querySelector('#viewport-host canvas');
  const gl = canvas.getContext('webgl2');
  const rendererLabel = gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL);
  const pixels = () => new Promise(resolve => requestAnimationFrame(() => {
    const bytes = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    resolve(bytes);
  }));
  await engine.setState({ singleMethod: 'tangram', blend: true, parallax: true, spin: false, wireframe: false });
  const snapshot = engine.snapshot;
  const { activeTriangles: triangles, currentShadedPct: { tangram6: area }, tangramFallbackActive, tangramFallbackReason } = snapshot;
  const pipeline = document.querySelector('.sheet-backdrop:not([hidden]) .sheet-dialog.is-pipeline');
  const verifiedBadge = pipeline?.querySelector('.quality-margin-bar.is-accent');
  const verifiedBadgeVisible = Boolean(verifiedBadge?.checkVisibility());
  const floorNote = document.querySelector('.floor-note').textContent;
  const pipelineNote = pipeline?.querySelector('.quality-margin-bar').textContent;
  const diagnosticNote = document.querySelector('.diag-sheet-item:nth-child(2) .sheet-prose')?.textContent;
  const fallback = await pixels();
  await engine.setState({ singleMethod: 'card' });
  const card = await pixels();
  const samePixels = fallback.every((value, i) => value === card[i]);
  const rendered = card.some((value, i) => i % 4 !== 3 && value !== card[i % 4]);
  return { triangles, area, samePixels, rendered, tangramFallbackActive, tangramFallbackReason,
    pipelineOpen: Boolean(pipeline), verifiedBadgeVisible, rendererLabel, floorNote, pipelineNote, diagnosticNote,
    tamper: window.__atlasTamper ?? null };
}

async function benchmarkRace() {
  const engine = window.__tangramDebug;
  await engine.setState({ sceneMode: 'forest' });
  const Decoder = window.DecompressionStream;
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  try {
    window.DecompressionStream = class {
      #decoder = new Decoder('gzip');
      writable = this.#decoder.writable;
      readable = this.#decoder.readable.pipeThrough(new TransformStream({
        async transform(chunk, controller) { await gate; controller.enqueue(chunk); },
      }));
    };
    const change = engine.setState({ species: 'windswept' });
    const benchmark = engine.runBenchmark().then(() => null, error => error.name);
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const before = engine.snapshot.state.species;
    release();
    await change;
    const { state, benchmarkRunning, benchmarkReport } = engine.snapshot;
    return { before, after: state.species, rejection: await benchmark, running: benchmarkRunning, savedReport: benchmarkReport };
  } finally {
    release();
    window.DecompressionStream = Decoder;
  }
}

function parseActiveTriangles(text) {
  const normalized = text.replace(/[۰-۹]/g, digit => String(digit.charCodeAt(0) - 0x06f0))
    .replace(/[٠-٩]/g, digit => String(digit.charCodeAt(0) - 0x0660))
    .replace(/[\u061c\u200e\u200f\u2066-\u2069]/g, '');
  return Number(normalized.match(/(\d+)\s+(?:of\s+\d+\s+(?:tris|triangles)\b|از\s+\d+\s+مثلث)/i)?.[1]
    ?? normalized.match(/(?:\b(2)-(?:tri|triangle)\b|کارت(?:\s+(?:کامل|پشتیبان))?\s+(2))/i)?.slice(1).find(Boolean));
}

async function inspectLive(views, sheet, parseCount) {
  const engine = window.__tangramDebug;
  const sceneCanvas = document.querySelector('#viewport-host canvas');
  const rows = [];
  const pathCounts = new WeakMap();
  const paths = new WeakMap();
  const moveTo = Path2D.prototype.moveTo;
  const clip = CanvasRenderingContext2D.prototype.clip;
  Path2D.prototype.moveTo = function (...args) {
    pathCounts.set(this, (pathCounts.get(this) ?? 0) + 1);
    return moveTo.apply(this, args);
  };
  CanvasRenderingContext2D.prototype.clip = function (...args) {
    const [path] = args;
    if (path instanceof Path2D && this.canvas.matches('.diag-canvas-square')) paths.set(this.canvas, pathCounts.get(path));
    return clip.apply(this, args);
  };
  const orbit = (key, steps) => {
    for (let i = 0; i < steps; i++) sceneCanvas.dispatchEvent(new KeyboardEvent('keydown', { key }));
  };
  try {
    for (const { species, leftSteps, upSteps = 0, expected } of views) {
      await engine.setState({ sceneMode: 'single', species, singleMethod: 'tangram', blend: true, parallax: true, wireframe: true, spin: false });
      orbit('ArrowLeft', leftSteps);
      orbit('ArrowUp', upSteps);
      for (const blend of [true, false, true]) {
        await engine.setState({ blend });
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const snapshot = engine.snapshot;
        const dialog = document.querySelector('.sheet-backdrop:not([hidden]) .sheet-dialog');
        const margin = dialog?.querySelector('.quality-margin-bar');
        const step = document.querySelector('.pipeline-strip .step-card:last-child .step-stat');
        const diagnostics = dialog?.querySelector('.diag-sheet-readout');
        const diagnosticCount = diagnostics?.checkVisibility() ? parseCount(diagnostics.textContent) : null;
        const waste = dialog?.querySelector('.diag-sheet-item:last-child canvas') ?? document.querySelector('.step-card:last-child canvas');
        const displayedCount = step?.checkVisibility() ? parseCount(step.textContent) : null;
        rows.push({ species, totalRows: snapshot.lutBytes.tangram / 20, leftSteps, upSteps, expected, blend, active: snapshot.activeTriangles, tangram: snapshot.tangramActiveTriangles,
          area: snapshot.currentShadedPct.tangram6, fallback: snapshot.tangramFallbackActive, reason: snapshot.tangramFallbackReason,
          lutBytes: snapshot.lutBytes, quality: snapshot.cutoutQuality ?? snapshot.tangramQuality,
          step: step?.textContent, displayedCount,
          diag: diagnostics?.checkVisibility() ? diagnostics.textContent : null, diagnosticCount, pathCount: paths.get(waste) ?? null,
          pipeline: dialog?.classList.contains('is-pipeline') ?? false, margin: margin?.checkVisibility() ? margin.textContent : null,
          verified: margin?.classList.contains('is-accent') ?? false, pipelineText: sheet === 'pipeline' ? dialog?.textContent : null });
      }
      orbit('ArrowDown', upSteps);
      orbit('ArrowRight', leftSteps);
    }
    return rows;
  } finally {
    Path2D.prototype.moveTo = moveTo;
    CanvasRenderingContext2D.prototype.clip = clip;
  }
}

function verifyLive(report, sheet, lang) {
  for (const item of report) {
    const { blend, active, tangram, fallback, reason, lutBytes } = item;
    assert.equal(active, tangram);
    assert.equal(fallback, !blend);
    assert.equal(reason, blend ? 'none' : 'mode');
    const rowCount = item.totalRows;
    assert(item.species === 'broadleaf' ? [3360, 4928].includes(rowCount) : rowCount === 3360);
    assert.equal(lutBytes.tangram, rowCount * 20);
    assert.equal(lutBytes.far, 896 * 8);
    if (blend) {
      assert.equal(active, item.expected, JSON.stringify(item));
      assert.equal(item.quality.totalRows, rowCount);
      assert.equal(item.quality.certifiedModes, 'blend+parallax');
      assert(item.quality.minAngleDeg >= 18);
    } else {
      assert.equal(active, 2);
      assert.equal(item.area, 100);
    }
    if (sheet === 'pipeline') {
      assert(item.pipeline && item.margin && item.verified === blend, JSON.stringify(item));
      const localized = item.pipelineText.replace(/[۰-۹]/g, digit => String(digit.charCodeAt(0) - 0x06f0));
      assert(localized.includes(`5×${rowCount}`));
      assert.match(localized, /2×896/);
      assert.match(item.pipelineText, lang === 'en' ? /Blend.{0,8}Parallax/s : /ترکیب\s*\+\s*عمق/s);
    } else {
      assert.equal(item.pathCount, active, JSON.stringify(item));
      if (sheet === 'diagnostics') {
        assert(item.diag && !item.pipeline, JSON.stringify(item));
        assert.equal(item.diagnosticCount, active, item.diag);
      } else {
        assert.equal(item.displayedCount, active, item.step);
        const text = item.step.replace(/[۰-۹]/g, digit => String(digit.charCodeAt(0) - 0x06f0));
        assert(Number(text.match(/(\d+)\s*[%٪]/)?.[1]) === Math.round(item.area), item.step);
      }
    }
  }
}

async function cpuApi(temp) {
  const { outputFiles } = await build({
    stdin: { contents: `
      export { denseTangramHoldout } from './scripts/cutout-holdout';
      export { auditTriangleWitnesses } from './scripts/cutout-baker';
      export { bakedCutouts } from './src/core/baked-cutouts';
      export { encodeFineAtlasCertificate, decodeFineAtlasCertificate, FINE_ALPHA_CAPS, validateAtlasCertificate, validateLiveFineAtlasCertificate } from './src/core/cutout-layout';
    `, resolveDir: root },
    bundle: true, format: 'esm', platform: 'node', write: false,
  });
  const file = join(temp, 'cpu.mjs');
  await writeFile(file, outputFiles[0].contents);
  return import(pathToFileURL(file).href);
}

function tamperPlan({ bakedCutouts, decodeFineAtlasCertificate, FINE_ALPHA_CAPS }, kind) {
  const { atlas, fineCert } = bakedCutouts.broadleaf;
  const coarse = gunzipSync(Buffer.from(atlas, 'base64'));
  const { fineAlpha, fineDepth } = decodeFineAtlasCertificate(fineCert);
  const [level, channel] = kind.split('-');
  const isAlpha = channel === 'alpha';
  const channelIndex = isAlpha ? 0 : 1;
  const plan = [];
  const scan = (x, y, i, fine) => {
    if (x % 256 < 4 || x % 256 >= 252 || y % 256 < 4 || y % 256 >= 252) return;
    const index = ((y >> 2) * 512 + (x >> 2)) * 4;
    const pixel = (y * 2048 + x) * 4 + 3;
    const alphaPresent = (coarse.readUInt16LE(index) & (1 << i)) !== 0;
    const lo = coarse[index + 2], hi = coarse[index + 3];
    if (isAlpha) {
      if (level === 'coarse' && !alphaPresent) plan.push([pixel, 1]);
      if (level === 'fine' && alphaPresent && fine < 255) plan.push([pixel, fine + 1]);
    } else {
      if (level === 'coarse' && lo > 0) plan.push([pixel, lo - 1]);
      else if (level === 'coarse' && hi < 255) plan.push([pixel, hi + 1]);
      else if (level === 'fine' && fine[0] <= fine[1]) {
        if (fine[0] > lo) plan.push([pixel, fine[0] - 1]);
        else if (fine[1] < hi) plan.push([pixel, fine[1] + 1]);
      }
    }
  };
  if (level === 'coarse') {
    for (let y = 16; y < 256 && plan.length < 1; y++) for (let x = 16; x < 256 && plan.length < 1; x++) {
      scan(x, y, ((y & 3) * 4 + (x & 3)));
    }
  } else {
    for (const block of isAlpha ? fineAlpha : fineDepth) {
      const tile = block.blockId >> 12, local = block.blockId & 4095;
      for (let i = 0; i < 16; i++) {
        const x = (tile & 7) * 256 + (local & 63) * 4 + (i & 3);
        const y = (tile >> 3) * 256 + (local >> 6) * 4 + (i >> 2);
        const offset = 2 * (block.mode === 0 ? ((i >> 2) & 2) + ((i >> 1) & 1) : i);
        const fine = isAlpha ? FINE_ALPHA_CAPS[block.codes[i]] : [block.bounds[offset], block.bounds[offset + 1]];
        scan(x, y, i, fine);
        if (plan.length) break;
      }
      if (plan.length) break;
    }
  }
  assert.equal(plan.length, 1, `No isolated one-byte ${kind} tamper found in the certificate`);
  return { kind, channelIndex, pixel: plan[0][0], changed: plan[0][1] };
}

function tamperAtlas(plan) {
  const NativeUint8Array = globalThis.Uint8Array;
  let albedo;
  globalThis.Uint8Array = new Proxy(NativeUint8Array, {
    construct(target, args, newTarget) {
      const bytes = Reflect.construct(target, args, newTarget);
      if (args.length !== 1 || args[0] !== 2048 * 2048 * 4) return bytes;
      if (!albedo) {
        albedo = bytes;
        return bytes;
      }
      globalThis.Uint8Array = NativeUint8Array;
      const buffer = plan.channelIndex === 0 ? albedo : bytes;
      // Rasterization and edge bleed finish before async certificate validation resumes.
      queueMicrotask(() => {
        const previous = buffer[plan.pixel];
        if (previous === plan.changed) throw Error('Atlas tamper would not change the live byte');
        buffer[plan.pixel] = plan.changed;
        globalThis.__atlasTamper = { ...plan, previous };
      });
      return bytes;
    },
  });
}

function observeTangramValidity() {
  const getUniformLocation = WebGL2RenderingContext.prototype.getUniformLocation;
  const uniforms = [];
  WebGL2RenderingContext.prototype.getUniformLocation = function (program, name) {
    const location = getUniformLocation.call(this, program, name);
    if (location && name === 'uTangramValid') uniforms.push({ gl: this, program, location });
    return location;
  };
  window.__readTangramValidity = () => uniforms.some(({ gl, program, location }) => gl.getUniform(program, location) === true);
}

async function swiftShaderView(names) {
  const engine = window.__tangramDebug;
  const frame = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  const results = [];
  for (const species of names) {
    await engine.setState({ sceneMode: 'single', species, singleMethod: 'tangram',
      blend: true, parallax: true, wireframe: true, spin: false });
    await frame();
    const tangram = engine.snapshot;
    const tangramAssetValid = window.__readTangramValidity();
    const floorNote = document.querySelector('.floor-note').textContent;
    await engine.setState({ singleMethod: 'star' });
    await frame();
    const star = engine.snapshot;
    results.push({ species, tangramAssetValid, bakeMs: tangram.bakeMs,
      tangram: { active: tangram.activeTriangles, area: tangram.currentShadedPct.tangram6,
        fallback: tangram.cutoutFallback, reason: tangram.tangramFallbackReason, floorNote },
      star: { active: star.activeTriangles, area: star.currentShadedPct.star16,
        fallback: star.cutoutFallback, floorNote: document.querySelector('.floor-note').textContent } });
  }
  await engine.setState({ species: 'broadleaf', singleMethod: 'tangram' });
  const canvas = document.querySelector('#viewport-host canvas');
  for (let i = 0; i < 40; i++) canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: -120, cancelable: true }));
  await frame();
  const close = engine.snapshot;
  const closeFallback = { reason: close.tangramFallbackReason, active: close.activeTriangles,
    area: close.currentShadedPct.tangram6, floorNote: document.querySelector('.floor-note').textContent };
  return { rendererLabel: engine.snapshot.forestStats.rendererLabel, protocol: location.protocol,
    width: innerWidth, height: innerHeight, dpr: devicePixelRatio, results, closeFallback };
}

async function fineAlphaFixture(api, html, dir) {
  const { atlas, fineCert } = api.bakedCutouts.broadleaf;
  const { pixel } = tamperPlan(api, 'coarse-alpha');
  const texel = (pixel-3)/4, x = texel % 2048, y = Math.floor(texel/2048);
  const bit = (y%4)*4 + x%4, offset = ((y>>2)*512+(x>>2))*4;
  const coarse = gunzipSync(Buffer.from(atlas,'base64'));
  coarse.writeUInt16LE(coarse.readUInt16LE(offset) | (1 << bit),offset);
  const blockId = ((y>>8)*8+(x>>8))*4096 + ((y%256)>>2)*64 + ((x%256)>>2);
  const codes = Array.from({length:16}, (_,i) => i === bit ? 0 : 3);
  const encoded = api.encodeFineAtlasCertificate({grid:8,tileSize:256,fineAlpha:[{blockId,codes}],fineDepth:[]});
  const entry = {atlas:gzipSync(coarse).toString('base64'),fineCert:{...fineCert,
    fineAlphaBlockCount:1,fineAlphaBase64:encoded.fineAlphaBase64}};
  const source = await readFile(html,'utf8');
  const token = 'fineAlphaBlockCount:0,fineAlphaBase64:"",fineDepthBlockCount:'+fineCert.fineDepthBlockCount+',';
  assert.equal(source.split(token).length,2);
  assert.equal(source.split(atlas).length,2);
  const file = join(dir,'fine-alpha.html');
  await writeFile(file,source.replace(atlas,entry.atlas).replace(token,
    'fineAlphaBlockCount:1,fineAlphaBase64:"'+encoded.fineAlphaBase64+'",fineDepthBlockCount:'+fineCert.fineDepthBlockCount+','));
  return {file, plan:tamperPlan({...api,bakedCutouts:{broadleaf:entry}},'fine-alpha')};
}

export async function captureWireframePairs(baseline, outDir) {
  const temp = await makeTemp('wireframe');
  const captures = [];
  const poses = species.flatMap(name => [18, 70].flatMap(elevation => ['dark', 'light'].map(theme =>
    ({ name, elevation, theme, blend: true }))));
  poses.push({ name: 'broadleaf', elevation: 'marked', theme: 'dark', blend: true });
  await withChrome(temp, async ({ navigate, run }) => {
    const pages = await auditPages(temp, baseline);
    await mkdir(outDir, { recursive: true });
    for (const [build, path] of Object.entries(pages)) {
      await navigate(path);
      for (const pose of [...poses, ...(build === 'candidate' ? [{ name: 'broadleaf', elevation: 18, theme: 'dark', blend: false }] : [])]) {
        const result = await run(`window.captureWireframe(${[pose.name, pose.elevation, pose.theme, pose.blend].map(v => JSON.stringify(v)).join(',')})`);
        const { png, ...readout } = result;
        if (build === 'candidate') assert(pose.blend ? [3, 4, 5, 6].includes(readout.activeTriangles) : readout.activeTriangles === 2);
        const file = `${build}-${pose.name}-${pose.elevation}-${pose.theme}${pose.blend ? '' : '-blend-off'}.png`;
        await writeFile(join(outDir, file), Buffer.from(png, 'base64'));
        captures.push({ build, file, ...pose, ...readout, elevation: pose.elevation });
      }
    }
  });
  await writeFile(join(outDir, 'wireframe-captures.json'), JSON.stringify(captures, null, 2));
}

async function main() {
  const [mode = 'forest', arg, ...flags] = process.argv.slice(2);
  const controls = ['coarse-alpha', 'coarse-depth', 'fine-alpha', 'fine-depth'];
  const modes = ['holdout', 'witnesses', 'forest', 'horizon', 'locked', 'locked-calibration', 'standalone',
    'missing-api', 'rejected-certificate', 'race', 'triangles', 'capture', 'swiftshader'];
  assert(modes.includes(mode), 'Usage: node scripts/check-cutouts.mjs [' + modes.join('|') + ']');
  const options = [arg, ...flags].filter(Boolean);
  const injectClip = options.includes('--inject-clip');
  const driver = mode === 'swiftshader' || options.includes('--swiftshader') ? 'swiftshader' : 'radeon';
  const temp = await makeTemp(mode);
  if (mode === 'holdout' || mode === 'witnesses') {
    const { denseTangramHoldout, auditTriangleWitnesses, bakedCutouts } = await cpuApi(temp);
    const atlasDir = resolve(options.find(value => !value.startsWith('--')) ?? join(work, 'tmp-s5'));
    for (const name of injectClip ? ['broadleaf'] : species) {
      const [alpha, depth] = await Promise.all(['alpha', 'depth'].map(async channel =>
        gunzipSync(await readFile(join(atlasDir, `${name}-${channel}.gz`)))));
      const payload = bakedCutouts[name];
      console.log(JSON.stringify(mode === 'witnesses' ? auditTriangleWitnesses(name,
        Buffer.from(payload.tangramV3Base64,'base64'),alpha,depth,payload.nearSplitR) :
        await denseTangramHoldout(name, alpha, depth, { quick: options.includes('--quick'), injectClip }, payload)));
    }
    return;
  }
  if (mode === 'capture') {
    assert(arg, 'Usage: node scripts/check-cutouts.mjs capture <output-directory> [baseline-html]');
    await captureWireframePairs(flags[0] ? resolve(flags[0]) : baselineHtml, resolve(arg));
    return;
  }
  const file = arg && !arg.startsWith('--') ? resolve(arg) : dist;
  if (mode === 'swiftshader') {
    const report = await withChrome(temp, async ({ call, run, navigate, viewport }) => {
      const { candidate } = await auditPages(temp);
      const live = [];
      if (!injectClip) {
        await call('Page.addScriptToEvaluateOnNewDocument', { source: `(${observeTangramValidity})()` });
        for (const [width, height, dpr] of [[390, 844, 3], [1440, 900, 1]]) {
          await viewport(width, height, dpr === 3, dpr);
          await navigate(file, { lang: 'en', theme: 'dark', viewport: width });
          await waitForApp(run);
          const result = await run(`(${swiftShaderView})(${JSON.stringify(species)})`, 120_000);
          assert.match(result.rendererLabel, swiftShader);
          assert.deepEqual([result.width, result.height, result.dpr, result.protocol], [width, height, dpr, 'file:']);
          assert.deepEqual(result.results.map(row => row.species), species);
          for (const row of result.results) {
            assert.equal(row.tangramAssetValid, true, JSON.stringify(row));
            assert(Number.isFinite(row.bakeMs) && row.bakeMs > 0, JSON.stringify(row));
            assert([3, 4, 5, 6].includes(row.tangram.active) && row.star.active === 16, JSON.stringify(row));
            assert.equal(row.tangram.reason, 'none', JSON.stringify(row));
            for (const method of [row.tangram, row.star]) {
              assert(!method.fallback && method.area > 0 && method.area < 100, JSON.stringify(row));
              assert.match(method.floorNote, /^Green line: tree \([\d.]+%\)$/);
            }
          }
          const { floorNote, ...closeFallback } = result.closeFallback;
          assert.deepEqual(closeFallback, { reason: 'guard', active: 2, area: 100 });
          assert.match(floorNote, /close range/i);
          live.push(result);
        }
      }
      await navigate(candidate);
      return { live, coverage: await run(`window.swiftShaderCheck(${injectClip})`, 120_000) };
    }, driver);
    console.log(JSON.stringify(report, null, 2));
    verifyGpu(report.coverage, swiftShader);
    if (injectClip) {
      assert.equal(report.coverage.results.length, 1);
      assert(report.coverage.results[0].missingSamples > 0, 'Clipped negative control must lose exact samples');
      process.exitCode = 1;
    } else {
      assert.deepEqual([...new Set(report.coverage.results.map(row => row.species))], species);
      for (const name of species) {
        const rows = report.coverage.results.filter(row => row.species === name);
        assert.deepEqual(rows.map(row => row.method), ['tangram', 'star', 'tangram', 'star', 'tangram', 'star']);
        for (const row of rows) {
          assert(row.tangramAssetValid === true && row.samples > 0 && row.missingSamples === 0, JSON.stringify(row));
          if (row.method === 'tangram') assert([3, 4, 5, 6].includes(row.activeTriangles), JSON.stringify(row));
          else assert(row.starFootprintSamples > 0 && row.starFootprintSamples < row.cardFootprintSamples, JSON.stringify(row));
        }
      }
      assert(report.coverage.clippedSamples > 0, 'MSAA sample-identity controls did not discriminate clipping');
    }
    return;
  }
  if (mode === 'standalone') {
    const html = await readFile(file);
    const sizes = { rawBytes: html.length, gzip9Bytes: gzipSync(html, { level: 9 }).length,
      sha256: createHash('sha256').update(html).digest('hex') };
    assert(sizes.rawBytes <= 2_100_000 && sizes.gzip9Bytes <= 1_230_000, JSON.stringify(sizes));
    await withChrome(temp, async ({ navigate, run }) => {
      await navigate(file);
      await waitForApp(run);
      assert.equal(await run('location.protocol'), 'file:');
      assert.match(await run('window.__tangramDebug.snapshot.forestStats.rendererLabel'), radeonD3D11);
      await run('new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))');
    });
    console.log(JSON.stringify({ file, ...sizes, errors: [] }));
    return;
  }
  if (mode === 'locked' || mode === 'locked-calibration') {
    const calibration = mode === 'locked-calibration';
    if (calibration) assert(arg && flags.length === 1,
      'Usage: node scripts/check-cutouts.mjs locked-calibration <v2-baseline.html> <calibration.json>');
    const report = await withChrome(temp, async ({ navigate, run }) => {
      const pages = await auditPages(temp, arg ? resolve(arg) : baselineHtml, calibration);
      await navigate(pages.baseline);
      const before = await run('window.lockedViewCheck()', 600_000);
      await navigate(pages.candidate);
      return compareLocked(before, await run('window.lockedViewCheck()', 600_000));
    });
    if (calibration) {
      const out = resolve(flags[0]);
      await mkdir(dirname(out), { recursive: true });
      await writeFile(out, JSON.stringify({ ...report, calibrationRef }, null, 2));
      console.log('Saved locked Radeon calibration to ' + out);
    } else {
      console.log(JSON.stringify(report, null, 2));
      if (report.failures.length) process.exitCode = 1;
    }
    return;
  }
  if (mode === 'forest' || mode === 'horizon') {
    const report = await withChrome(temp, async ({ run, navigate }) => {
      let auditFile;
      if (mode === 'forest') ({ candidate: auditFile } = await auditPages(temp));
      else {
        const { outputFiles } = await build({ entryPoints: [join(root, 'scripts', 'horizon-check-page.ts')],
          write: false, bundle: true, format: 'iife', minify: true });
        auditFile = join(temp, 'horizon.html');
        await writeFile(auditFile, '<!doctype html><meta charset=utf-8>' + htmlScript(outputFiles[0].text));
      }
      await navigate(auditFile);
      return run(mode === 'forest' ? `window.gpuCheck(${injectClip}, ${options.includes('--default-framebuffer')})` : 'window.horizonCheck()', 900_000);
    });
    console.log(JSON.stringify(report, null, 2));
    if (injectClip) {
      verifyGpu(report);
      assert(report.certified.length === 1 && report.certified[0].missingSamples > 0, 'Clipped negative control must lose exact samples');
      process.exitCode = 1;
    } else if (mode === 'forest') {
      assert.equal(report.defaultFramebuffer, options.includes('--default-framebuffer'));
      verifyForest(report);
    }
    else verifyHorizon(report);
    return;
  }
  await access(file);
  if (mode === 'rejected-certificate' || mode === 'missing-api') {
    const api = mode === 'rejected-certificate' ? await cpuApi(temp) : undefined;
    const scenarios = api ? controls : [null];
    const report = [];
    for (const scenario of scenarios) {
      const caseTemp = await makeTemp(scenario ?? mode);
      let fixture, plan;
      const result = await withChrome(caseTemp, async ({ call, run, navigate }) => {
        fixture = scenario === 'fine-alpha' && !api.bakedCutouts.broadleaf.fineCert.fineAlphaBlockCount
          ? await fineAlphaFixture(api, file, caseTemp) : null;
        plan = fixture?.plan ?? (scenario ? tamperPlan(api, scenario) : null);
        if (fixture) {
          await navigate(fixture.file);
          await waitForApp(run);
          const clean = await run(`(async () => {
            const engine = window.__tangramDebug;
            await engine.setState({singleMethod:'tangram',blend:true,parallax:true,spin:false});
            const { activeTriangles, tangramFallbackReason } = engine.snapshot;
            return { activeTriangles, tangramFallbackReason };
          })()`);
          assert(clean.activeTriangles >= 3 && clean.tangramFallbackReason === 'none', 'Clean fine-alpha fixture rejected');
        }
        const source = plan ? `(${tamperAtlas})(${JSON.stringify(plan)})` : 'delete window.DecompressionStream';
        await call('Page.addScriptToEvaluateOnNewDocument', { source });
        await navigate(fixture?.file ?? file, { lang: 'en' }, 'pipeline');
        await waitForApp(run);
        return run(`(${fallbackSmoke})()`);
      }, driver).finally(async () => {
        if (fixture) await unlink(fixture.file);
      });
      const { tamper, rendererLabel, floorNote, pipelineNote, diagnosticNote, ...smoke } = result;
      assert.deepEqual(smoke, { triangles: 2, area: 100, samePixels: true, rendered: true, tangramFallbackActive: true,
        tangramFallbackReason: 'invalid', pipelineOpen: true, verifiedBadgeVisible: false });
      assert.match(rendererLabel, driver === 'swiftshader' ? swiftShader : radeonD3D11);
      assert.match(floorNote, /unverified/i);
      for (const note of [pipelineNote, diagnosticNote]) assert.match(note, /verification was unavailable or did not pass/i);
      for (const note of [floorNote, pipelineNote, diagnosticNote]) {
        assert.doesNotMatch(note, /close range|small viewport/i);
      }
      if (plan) {
        assert.deepEqual({ ...tamper, previous: undefined }, { ...plan, previous: undefined });
        assert(Number.isInteger(tamper.previous) && tamper.previous !== tamper.changed);
      }
      report.push(result);
    }
    console.log(JSON.stringify(report, null, 2));
    return;
  }
  await withChrome(temp, async ({ run, navigate }) => {
    if (mode === 'race') {
      await navigate(file);
      await waitForApp(run);
      const report = await run(`(${benchmarkRace})()`, 120_000);
      assert.deepEqual(report, { before: 'broadleaf', after: 'windswept', rejection: 'AbortError', running: false, savedReport: null });
      console.log(JSON.stringify(report));
    } else {
      const views = [
        { species: 'broadleaf', leftSteps: 0, expected: 6 },
        { species: 'conifer', leftSteps: 4, expected: 5 },
        { species: 'conifer', leftSteps: 0, upSteps: 6, expected: 4 },
        { species: 'conifer', leftSteps: 21, upSteps: 6, expected: 3 },
        { species: 'windswept', leftSteps: 0, expected: 6 },
      ];
      for (const lang of ['en', 'fa']) for (const sheet of ['', 'diagnostics', 'pipeline']) {
        await navigate(file, { lang }, sheet);
        await waitForApp(run);
        const report = await run(`(${inspectLive})(${JSON.stringify(views)}, ${JSON.stringify(sheet)}, ${parseActiveTriangles})`, 120_000);
        verifyLive(report, sheet, lang);
        console.log(JSON.stringify({ lang, sheet, report }));
      }
    }
  });
}

export function exitIfGamingDeferred(error) {
  if (error?.exitCode !== 3) throw error;
  console.error(error.message);
  process.exitCode = 3;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  await main().catch(exitIfGamingDeferred);
}

export { parseActiveTriangles, tamperAtlas, tamperPlan, cpuApi, fineAlphaFixture };
