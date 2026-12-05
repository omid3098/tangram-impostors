import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { access, mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
export const species = ['broadleaf', 'conifer', 'windswept'];
export const radeonD3D11 = /Radeon.*Direct3D11/i;

export async function makeTemp(prefix) {
  return mkdtemp(join(tmpdir(), `tangram-${prefix}-`));
}

// Node 22+ on Windows. The separate profile keeps DevTools and settings off the user's Chrome.
export async function withChrome(temp, runTask) {
  const chrome = spawn(process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe', [
    '--headless=new', '--enable-gpu', '--use-angle=d3d11', '--remote-debugging-port=0',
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
    const viewport = (width = 1440, height = 900, mobile = false) =>
      call('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile });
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

function verifyForest(report) {
  assert.match(report.rendererLabel, radeonD3D11);
  assert.equal(report.samples, 4);
  assert.equal(report.layoutTrees, 50_000);
  assert.deepEqual(report.results.map(result => `${result.species}:${result.width}x${result.height}`).sort(),
    [...species.map(name => `${name}:900x540`), 'windswept:979x900'].sort());
  for (const result of report.results) {
    assert(result.certifiedTrees > 0 && result.referenceSamples > 0, 'The regression rendered no certified reference coverage');
    assert.equal(result.fallbackTrees, 0, JSON.stringify(result.fallbackExamples));
    assert.deepEqual(Object.keys(result.tallies).sort(), ['far1', 'star', 'strips', 'tangram']);
    for (const [method, tally] of Object.entries(result.tallies)) {
      assert.equal(tally.missingIdentityPixels, 0, `${result.species} ${method} lost exact MSAA samples`);
      assert.equal(tally.missingSamples, 0, `${result.species} ${method} lost exact MSAA samples`);
    }
  }
}

function verifyHorizon(report) {
  assert.equal(report.testedPairs, 371);
  assert.match(report.rendererLabel, radeonD3D11);
  assert.equal(report.samples, 4);
  assert.deepEqual(report.failures, []);
  assert.equal(report.keyboard.azimuth, 45);
  assert.equal(report.keyboard.liveTangramPct, report.keyboard.gpuTangramPct);
  assert.deepEqual(report.timings.map(item => item.species).sort(), species);
  for (const item of report.timings) {
    assert.equal(item.validHorizonRows, 112);
    assert.equal(item.validRows, 896);
  }
  assert(report.timings.find(item => item.species === 'windswept').maxTangramPct <= 45);
  for (const name of species) {
    for (const distance of [4, 8]) {
      const checks = report.basisChecks.filter(check => check.species === name && check.distance === distance);
      assert.equal(checks.length, 7);
      assert(checks.every(check => check.gpuCertified && check.triangleCount > 0));
      assert.equal(checks[0].gpuPole, false);
      assert.equal(checks.at(-1).gpuPole, true);
    }
    const diagonals = report.diagonalChecks.filter(check => check.species === name);
    assert.equal(diagonals.length, 3);
    assert(diagonals.every(check => check.gpuCertified && check.triangleCount === 2));
  }
}

async function fallbackSmoke() {
  const engine = window.__tangramDebug;
  const canvas = document.querySelector('#viewport-host canvas');
  const gl = canvas.getContext('webgl2');
  const pixels = () => new Promise(resolve => requestAnimationFrame(() => {
    const bytes = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    resolve(bytes);
  }));
  await engine.setState({ singleMethod: 'tangram', wireframe: false });
  const snapshot = engine.snapshot;
  const { activeTriangles: triangles, currentShadedPct: { tangram6: area } } = snapshot;
  const tangramFallbackActive = snapshot.tangramFallbackActive ?? snapshot.cutoutFallback;
  const pipeline = document.querySelector('.sheet-backdrop:not([hidden]) .sheet-dialog.is-pipeline');
  const verifiedBadge = pipeline?.querySelector('.quality-margin-bar.is-accent');
  const verifiedBadgeVisible = Boolean(verifiedBadge?.checkVisibility());
  const fallback = await pixels();
  await engine.setState({ singleMethod: 'card' });
  const card = await pixels();
  const samePixels = fallback.every((value, i) => value === card[i]);
  const rendered = card.some((value, i) => i % 4 !== 3 && value !== card[i % 4]);
  return { triangles, area, samePixels, rendered, tangramFallbackActive, pipelineOpen: Boolean(pipeline), verifiedBadgeVisible };
}

async function benchmarkRace() {
  const engine = window.__tangramDebug;
  await engine.setState({ sceneMode: 'forest' });
  const Decoder = window.DecompressionStream;
  let release;
  const gate = new Promise(resolve => { release = resolve; });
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
}

// Read the same path and source alpha the app uses for its Wasted Sky canvas.
async function withWasteProbe(work) {
  const paths = new WeakMap();
  const moveTo = Path2D.prototype.moveTo;
  const clip = CanvasRenderingContext2D.prototype.clip;
  const drawImage = CanvasRenderingContext2D.prototype.drawImage;
  let latest;
  Path2D.prototype.moveTo = function (...args) {
    paths.set(this, (paths.get(this) ?? 0) + 1);
    return moveTo.apply(this, args);
  };
  CanvasRenderingContext2D.prototype.clip = function (...args) {
    const [path] = args;
    if (path instanceof Path2D && this.canvas.matches('.diag-canvas-square')) {
      latest = { context: this, path, triangles: paths.get(path) ?? 0 };
    }
    return clip.apply(this, args);
  };
  CanvasRenderingContext2D.prototype.drawImage = function (image, ...args) {
    if (latest?.context === this && args.length === 4 && image instanceof HTMLCanvasElement) {
      Object.assign(latest, { image, rectangle: args });
    }
    return drawImage.call(this, image, ...args);
  };
  try {
    return await work(() => latest);
  } finally {
    Path2D.prototype.moveTo = moveTo;
    CanvasRenderingContext2D.prototype.clip = clip;
    CanvasRenderingContext2D.prototype.drawImage = drawImage;
  }
}

async function triangleCounts(names, probe) {
  const engine = window.__tangramDebug;
  const canvas = document.querySelector('#viewport-host canvas');
  const key = name => canvas.dispatchEvent(new KeyboardEvent('keydown', { key: name, cancelable: true }));
  const summaries = [];
  const collapsed = [];
  for (const species of names) {
    await engine.setState({ sceneMode: 'single', species, singleMethod: 'tangram', spin: false });
    summaries.push({ species: engine.snapshot.state.species, quality: engine.snapshot.tangramQuality });
  }
  // Start with the original windswept repro, then find an apex from the current certificate.
  for (let i = 0; i < 31; i++) key('ArrowRight');
  await probe(async latest => {
    for (const species of [...names].reverse()) {
      await engine.setState({ species });
      for (let elevation = 0; elevation < 3; elevation++) {
        for (let azimuth = 0; azimuth < 72; azimuth++) {
          const previous = latest();
          await engine.setState({});
          const { activeTriangles, tangramActiveTriangles, cutoutFallback, view } = engine.snapshot;
          const drawn = latest();
          if (!drawn || previous === drawn) throw Error('Could not inspect current diagnostic cutout path');
          if (!cutoutFallback && drawn.triangles % 2 === 1) {
            collapsed.push({ species, activeTriangles, tangramActiveTriangles, diagnosticTriangles: drawn.triangles, view });
            break;
          }
          key('ArrowRight');
        }
        if (collapsed.some(item => item.species === species)) break;
        if (elevation < 2) for (let i = 0; i < 6; i++) key('ArrowUp');
      }
      if (collapsed.length) break;
      for (let i = 0; i < 12; i++) key('ArrowDown');
    }
  });
  return { summaries, collapsed };
}

function verifyTriangles(report) {
  assert.deepEqual(report.summaries.map(item => item.species), species);
  for (const { species, quality } of report.summaries) {
    assert(quality, `${species} did not report tangramQuality`);
    assert(quality.minAngleDeg >= 18, `${species} minimum angle`);
    assert(quality.minAngleGuard48Deg >= 18, `${species} guarded 48px minimum angle`);
    assert(quality.minAngleGuard24Deg >= 15, `${species} guarded 24px minimum angle`);
    assert(quality.maxAspect <= 8, `${species} maximum aspect`);
    assert(quality.maxSlope <= 3, `${species} maximum slope`);
    assert.equal(quality.sliverCount, 0, `${species} slivers`);
  }
  assert(report.collapsed.length > 0, 'No certified apex-collapsed row was exercised');
  for (const row of report.collapsed) {
    assert([1, 3, 5].includes(row.diagnosticTriangles), JSON.stringify(row));
    assert.equal(row.activeTriangles, row.diagnosticTriangles);
    assert.equal(row.tangramActiveTriangles, row.diagnosticTriangles);
  }
}

async function capturePose(pose) {
  const engine = window.__tangramDebug;
  const canvas = document.querySelector('#viewport-host canvas');
  await engine.setState({ sceneMode: 'single', species: pose.species, singleMethod: 'tangram', wireframe: true,
    blend: true, parallax: true, spin: false });
  if (pose.orbit) {
    const key = pose.orbit < 0 ? 'ArrowDown' : 'ArrowUp';
    for (let i = 0; i < Math.abs(pose.orbit); i++) canvas.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
    canvas.dispatchEvent(new KeyboardEvent('keyup', { key, bubbles: true }));
  }
  for (let i = 0; i < (pose.zoom ?? 0); i++) {
    canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: -120, bubbles: true, cancelable: true }));
  }
  // Mark the stage active at the final pose, including when a capture uses the default camera.
  canvas.dispatchEvent(new WheelEvent('wheel', { bubbles: true }));
  await engine.setState({});
  const selected = engine.snapshot;
  return { gridU: selected.view.gridU, gridV: selected.view.gridV, shadedAreaPct: selected.currentShadedPct.tangram6 };
}

async function waitForWireframeReadout(pose, selected) {
  const engine = window.__tangramDebug;
  const normalize = value => (value ?? '').replace(/[۰-۹]/g, digit => String(digit.charCodeAt(0) - 0x06f0))
    .replace(/[\u061c\u200e\u200f\u2066-\u2069]/g, '').replace(/٪/g, '%');
  const percent = text => Number(text.match(/(\d+)\s*%/)?.[1]);
  const deadline = performance.now() + 8_000;
  let readings;
  do {
    const snapshot = engine.snapshot;
    const { state, view } = snapshot;
    const shadedAreaPct = snapshot.shadedAreaPct ?? snapshot.currentShadedPct.tangram6;
    const activeTriangles = snapshot.tangramActiveTriangles ?? snapshot.activeTriangles;
    const barText = normalize(document.querySelector('.bar-row.is-active .bar-metric')?.textContent);
    const wasteText = normalize(document.querySelector('.pipeline-strip .step-card:last-child .step-stat')?.textContent);
    const displayedShadedPct = percent(barText);
    const displayedWasteShadedPct = percent(wasteText);
    const displayedActiveTriangles = Number(wasteText.match(/(\d+)\s*(?:مثلث|tris?\b)/)?.[1]);
    readings = { azimuthDeg: view.azimuthDeg, elevationDeg: view.elevationDeg, gridU: view.gridU, gridV: view.gridV,
      shadedAreaPct, activeTriangles, displayedShadedPct, displayedWasteShadedPct, displayedActiveTriangles };
    if (state.species === pose.species && state.wireframe && state.singleMethod === 'tangram'
      && !(snapshot.tangramFallbackActive ?? snapshot.cutoutFallback)
      && Math.abs(view.gridU - selected.gridU) < 1e-6 && Math.abs(view.gridV - selected.gridV) < 1e-6
      && Number.isFinite(shadedAreaPct) && shadedAreaPct === selected.shadedAreaPct
      && shadedAreaPct === snapshot.currentShadedPct.tangram6
      && displayedShadedPct === Math.round(shadedAreaPct) && displayedWasteShadedPct === Math.round(shadedAreaPct)
      && displayedActiveTriangles === activeTriangles) return readings;
    await new Promise(resolve => requestAnimationFrame(resolve));
  } while (performance.now() < deadline);
  throw Error(`${pose.name} UI did not match the selected cutout: ${JSON.stringify({ selected, readings })}`);
}

async function regionalDeadspace(probe) {
  return probe(async latest => {
    await window.__tangramDebug.setState({});
    const mask = latest();
    if (!mask?.image || !mask.triangles) throw Error('No Wasted Sky diagnostic path or silhouette at the broadleaf pose');
    const { context, path, image, rectangle: [left, top, width, height] } = mask;
    const reference = image.getContext('2d').getImageData(0, 0, image.width, image.height).data;
    const bins = ['trunk', 'lowerCrown', 'upperCap'].map(region => ({ region, cutoutSamples: 0, emptySampleEquivalents: 0 }));
    const dx = width / image.width, dy = height / image.height;
    // Sample the path at the centers of the reference mask's texels, including cutout overhang.
    for (let row = Math.floor(-top / dy); top + (row + 0.5) * dy < context.canvas.height; row++) {
      const y = top + (row + 0.5) * dy;
      const v = 1 - (row + 0.5) / image.height;
      const bin = bins[v < 0.36 ? 0 : v < 0.65 ? 1 : 2];
      for (let col = Math.floor(-left / dx); left + (col + 0.5) * dx < context.canvas.width; col++) {
        const x = left + (col + 0.5) * dx;
        if (!context.isPointInPath(path, x, y)) continue;
        const alpha = row >= 0 && row < image.height && col >= 0 && col < image.width
          ? reference[(row * image.width + col) * 4 + 3] : 0;
        bin.cutoutSamples++;
        bin.emptySampleEquivalents += 1 - alpha / 255;
      }
    }
    if (bins.some(bin => !bin.cutoutSamples)) throw Error('The broadleaf cutout did not cover all three measurement regions');
    return { referenceResolution: [image.width, image.height], regions: bins.map(bin => ({
      ...bin, emptySkyPct: 100 * bin.emptySampleEquivalents / bin.cutoutSamples,
    })) };
  });
}

async function capture(session, file, outDir) {
  const { call, run, navigate, viewport } = session;
  const captures = [];
  const matrix = [];
  const pipelineLayouts = [];
  const inspectionPoses = [];
  async function prepare(name, width, height, theme, lang = 'fa', sheet = '') {
    await viewport(width, height, width === 390);
    await navigate(file, { theme, lang, capture: name }, sheet);
    await waitForApp(run);
    const state = await run(`({
      theme: document.documentElement.dataset.theme, lang: document.documentElement.lang,
      sheet: document.querySelector('.sheet-backdrop:not([hidden]) .sheet-dialog')?.classList.contains('is-pipeline') ? 'pipeline'
        : document.querySelector('.sheet-backdrop:not([hidden]) .sheet-dialog') ? 'diagnostics' : ''
    })`);
    assert.deepEqual(state, { theme, lang, sheet });
  }
  async function screenshot(name, verify) {
    await run('document.fonts.ready.then(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))');
    const readout = await verify?.();
    const { data } = await call('Page.captureScreenshot', { format: 'png', fromSurface: true, captureBeyondViewport: false });
    const filename = join(outDir, `${name}.png`);
    await writeFile(filename, Buffer.from(data, 'base64'));
    captures.push(filename);
    return readout;
  }

  const poses = [
    { name: 'broadleaf-default-wireframe', species: 'broadleaf' },
    { name: 'broadleaf-close-wireframe', species: 'broadleaf', orbit: -2, zoom: 4 },
    { name: 'conifer-wireframe', species: 'conifer' },
    { name: 'windswept-wireframe', species: 'windswept' },
    { name: 'overhead-wireframe', species: 'broadleaf', orbit: 16 },
    { name: 'horizon-wireframe', species: 'broadleaf', orbit: -5 },
  ];
  let broadleafRegionalDeadspace;
  await mkdir(outDir, { recursive: true });
  for (const [width, height, size] of [[1440, 900, 'desktop'], [390, 844, 'phone']]) {
    for (const theme of ['dark', 'light']) {
      for (const lang of ['fa', 'en']) {
        const context = { width, height, theme, lang };
        const tag = `${size}-${width}-${theme}${lang === 'fa' ? '' : '-en'}`;
        for (const view of ['main', 'pipeline', 'pipeline-margin', 'diagnostics']) {
          const sheet = view === 'pipeline-margin' ? 'pipeline' : view === 'main' ? '' : view;
          const name = view === 'main' ? tag
            : theme === 'dark' && lang === 'fa' ? `${size}-${view}-dark` : `${tag}-${view}`;
          await prepare(name, width, height, theme, lang, sheet);
          const readout = await screenshot(name, sheet === 'pipeline' ? () => run(`(() => {
            const body = document.querySelector('.sheet-dialog.is-pipeline .sheet-body');
            const target = body.querySelector('.quality-margin-bar.is-accent') ?? body.querySelector('.cutoff-list');
            if (${view === 'pipeline-margin'}) target.scrollIntoView({ block: 'center', behavior: 'instant' });
            else body.scrollTop = 0;
            const { scrollHeight, clientHeight, scrollTop, offsetWidth, clientWidth } = body;
            const range = body.getBoundingClientRect();
            const element = target.getBoundingClientRect();
            return { scrollHeight, clientHeight, scrollTop, gutterPx: offsetWidth - clientWidth,
              scrollbarWidth: getComputedStyle(body).scrollbarWidth,
              scrollbarDisplay: getComputedStyle(body, '::-webkit-scrollbar').display,
              targetVisible: element.top >= range.top && element.bottom <= range.bottom,
              marginBadgePresent: target.classList.contains('quality-margin-bar') };
          })()`) : undefined);
          matrix.push({ ...context, view, filename: `${name}.png` });
          if (readout) {
            if (view === 'pipeline-margin') assert(readout.targetVisible, JSON.stringify({ ...context, readout }));
            pipelineLayouts.push({ ...context, view, ...readout });
          }
        }
        for (const pose of poses) {
          const canonical = width === 1440 && theme === 'dark' && lang === 'fa';
          const name = canonical ? pose.name : `${tag}-${pose.name}`;
          await prepare(name, width, height, theme, lang);
          const selected = await run(`(${capturePose})(${JSON.stringify(pose)})`);
          const readout = await screenshot(name, () =>
            run(`(${waitForWireframeReadout})(${JSON.stringify(pose)}, ${JSON.stringify(selected)})`));
          assert.equal(readout.displayedShadedPct, Math.round(readout.shadedAreaPct));
          assert.equal(readout.displayedWasteShadedPct, Math.round(readout.shadedAreaPct));
          assert.equal(readout.displayedActiveTriangles, readout.activeTriangles);
          const view = { ...pose, ...context, ...readout, filename: `${name}.png` };
          matrix.push({ ...context, view: pose.name, filename: view.filename });
          inspectionPoses.push(view);
          if (canonical && pose.name === 'broadleaf-close-wireframe') {
            assert(Math.abs(view.azimuthDeg - 35) < 0.1 && view.elevationDeg >= 2 && view.elevationDeg <= 18, JSON.stringify(view));
            broadleafRegionalDeadspace = { pose: view, ...await run(`(${regionalDeadspace})(${withWasteProbe})`) };
          }
        }
      }
    }
  }
  return { file, captures, matrix, pipelineLayouts, inspectionPoses, broadleafRegionalDeadspace };
}

async function main() {
  const [mode = 'forest', arg, captureHtml] = process.argv.slice(2);
  const usage = 'Usage: node scripts/check-cutouts.mjs [forest|horizon|missing-api|rejected-certificate|race|triangles] [htmlPath] or capture <outDir> [htmlPath]';
  assert(['forest', 'horizon', 'missing-api', 'rejected-certificate', 'race', 'triangles', 'capture'].includes(mode), usage);
  assert(mode !== 'capture' || arg, usage);
  const temp = await makeTemp(mode);
  let file = (mode === 'capture' ? captureHtml : arg) ? resolve(mode === 'capture' ? captureHtml : arg) : join(root, 'dist', 'index.html');
  if (mode === 'forest' || mode === 'horizon') {
    const { outputFiles } = await build({
      entryPoints: [join(root, 'scripts', mode === 'forest' ? 'forest-msaa-page.ts' : 'horizon-check-page.ts')],
      write: false, bundle: true, format: 'iife', minify: true,
    });
    file = join(temp, `${mode}.html`);
    await writeFile(file, '<!doctype html><meta charset=utf-8><script>' + outputFiles[0].text.replace(/<\/script/gi, '<\\/script') + '</script>');
  }
  await access(file);
  await withChrome(temp, async session => {
    const { call, run, navigate, errors } = session;
    const beforeLoad = {
      'missing-api': 'delete window.DecompressionStream',
      'rejected-certificate': 'window.DecompressionStream = class { constructor() { return new TransformStream({ transform() { throw Error("Rejected certificate stream"); } }); } }',
    }[mode];
    if (beforeLoad) await call('Page.addScriptToEvaluateOnNewDocument', { source: beforeLoad });
    if (mode === 'capture') {
      const outDir = resolve(arg);
      const report = await capture(session, file, outDir);
      assert.deepEqual(errors, [], 'Chromium console or page errors');
      const json = JSON.stringify({ ...report, errors }, null, 2);
      await writeFile(join(outDir, 'capture-report.json'), `${json}\n`);
      console.log(json);
      return;
    }
    await navigate(file, {}, beforeLoad ? 'pipeline' : '');
    let report;
    if (mode === 'forest' || mode === 'horizon') {
      report = await run(mode === 'forest' ? 'window.gpuCheck()' : 'window.horizonCheck()', 300_000);
    } else {
      await waitForApp(run);
      const expression = {
        race: `(${benchmarkRace})()`,
        triangles: `(${triangleCounts})(${JSON.stringify(species)}, ${withWasteProbe})`,
        'missing-api': `(${fallbackSmoke})()`,
        'rejected-certificate': `(${fallbackSmoke})()`,
      }[mode];
      report = await run(expression, 120_000);
    }
    console.log(JSON.stringify({ ...report, errors }, null, 2));
    if (mode === 'forest') verifyForest(report);
    else if (mode === 'horizon') verifyHorizon(report);
    else if (mode === 'triangles') verifyTriangles(report);
    else if (mode === 'race') {
      assert.deepEqual(report, { before: 'broadleaf', after: 'windswept', rejection: 'AbortError', running: false, savedReport: null });
    } else {
      assert.deepEqual(report, { triangles: 2, area: 100, samePixels: true, rendered: true,
        tangramFallbackActive: true, pipelineOpen: true, verifiedBadgeVisible: false });
    }
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  await main();
}
