import type { WebGLRenderer } from 'three';
import type { BenchmarkReport, BenchmarkRow, ForestElevationPreset, ForestMethodId, SpeciesId } from '../core/types';

export const FOREST_ELEVATIONS = [8, 45, 85] as const;
export const FOREST_METHODS = ['tangram6', 'tangramLod', 'star16', 'starLod', 'strips16', 'card2'] as const;

const WARMUP_ROUNDS = 2;
const SAMPLE_ROUNDS = 8;
const QUERY_LIMIT = 12;
const QUERY_DRAIN_FRAMES = 24;
const MIN_GPU_SAMPLES = 6;
export type ForestDrawStats = Pick<BenchmarkRow, 'visibleTrees' | 'submittedTriangles' | 'activeTriangles' | 'midCount' | 'farCount' | 'drawCalls' | 'meanShadedPct'>;

interface TimerQueryExtension {
  TIME_ELAPSED_EXT: number;
  GPU_DISJOINT_EXT: number;
}

interface BenchmarkOptions {
  renderer: WebGLRenderer;
  species: SpeciesId;
  treeCount: number;
  lodThresholdPx: number;
  blend: boolean;
  parallax: boolean;
  signal: AbortSignal;
  prepareElevation(elevation: ForestElevationPreset): void;
  prepareMethod(method: ForestMethodId): ForestDrawStats;
  render(): void;
  onProgress(progress: number): void;
}

interface SampleRow {
  method: ForestMethodId;
  elevationDeg: ForestElevationPreset;
  stats?: ForestDrawStats;
  gpu: number[];
  intervals: number[];
}

export function getRendererIdentity(gl: WebGL2RenderingContext | WebGLRenderingContext) {
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const unmasked = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : null;
  const rendererLabel = String(unmasked || gl.getParameter(gl.RENDERER));
  return { rendererLabel, isSoftwareRenderer: /swiftshader|llvmpipe|software/i.test(rendererLabel) };
}

function nextFrame(signal: AbortSignal): Promise<number> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    const request = requestAnimationFrame((time) => {
      signal.removeEventListener('abort', abort);
      resolve(time);
    });
    function abort() {
      cancelAnimationFrame(request);
      reject(signal.reason);
    }
    signal.addEventListener('abort', abort, { once: true });
  });
}

function percentile(samples: number[], fraction: number): number {
  const position = (samples.length - 1) * fraction;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  return samples[lower] + (samples[upper] - samples[lower]) * (position - lower);
}

export async function runForestBenchmark(options: BenchmarkOptions): Promise<BenchmarkReport> {
  const { renderer, species, treeCount, lodThresholdPx, blend, parallax, signal } = options;
  signal.throwIfAborted();
  // WebGLRenderer has required WebGL2 since Three.js r163.
  const gl = renderer.getContext() as WebGL2RenderingContext;
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2') as TimerQueryExtension | null;
  const identity = getRendererIdentity(gl);
  const pending: Array<{ query: WebGLQuery; row: SampleRow }> = [];
  const rows: SampleRow[] = FOREST_ELEVATIONS.flatMap((elevationDeg) =>
    FOREST_METHODS.map((method) => ({ method, elevationDeg, gpu: [], intervals: [] })));
  const totalFrames = rows.length * (WARMUP_ROUNDS + SAMPLE_ROUNDS);
  let completedFrames = 0;
  let gpuValid = timer !== null;

  function releaseQueries() {
    for (const { query } of pending) gl.deleteQuery(query);
    pending.length = 0;
  }

  function collect() {
    signal.throwIfAborted();
    if (gl.isContextLost()) throw new Error('WebGL context lost during the forest benchmark.');
    if (!timer || !gpuValid) return;
    if (gl.getParameter(timer.GPU_DISJOINT_EXT)) {
      gpuValid = false;
      releaseQueries();
      return;
    }
    while (pending.length && gl.getQueryParameter(pending[0].query, gl.QUERY_RESULT_AVAILABLE)) {
      const { query, row } = pending.shift()!;
      const elapsedMs = Number(gl.getQueryParameter(query, gl.QUERY_RESULT)) / 1e6;
      if (elapsedMs > 0 && Number.isFinite(elapsedMs)) row.gpu.push(elapsedMs);
      gl.deleteQuery(query);
    }
  }

  signal.addEventListener('abort', releaseQueries, { once: true });
  try {
    options.onProgress(0);
    for (const [elevationIndex, elevation] of FOREST_ELEVATIONS.entries()) {
      signal.throwIfAborted();
      options.prepareElevation(elevation);
      const atElevation = rows.slice(elevationIndex * FOREST_METHODS.length, (elevationIndex + 1) * FOREST_METHODS.length);
      let start = await nextFrame(signal);
      for (let round = 0; round < WARMUP_ROUNDS + SAMPLE_ROUNDS; round++) {
        const measure = round >= WARMUP_ROUNDS;
        // Rotate and reverse the order to distribute pipeline and thermal drift.
        const offset = (round + elevationIndex) % atElevation.length;
        const step = Math.floor(round / atElevation.length) % 2 === 0 ? 1 : atElevation.length - 1;
        for (let index = 0; index < atElevation.length; index++) {
          collect();
          const row = atElevation[(offset + index * step) % atElevation.length];
          row.stats = options.prepareMethod(row.method);
          const query = measure && gpuValid && pending.length < QUERY_LIMIT ? gl.createQuery() : null;
          if (query && timer) {
            pending.push({ query, row });
            gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
          }
          try {
            options.render();
          } finally {
            if (query && timer) gl.endQuery(timer.TIME_ELAPSED_EXT);
          }
          const end = await nextFrame(signal);
          if (measure) row.intervals.push(end - start);
          start = end;
          completedFrames++;
        }
        options.onProgress(completedFrames / (totalFrames + 1));
      }
    }
    for (let frame = 0; frame < QUERY_DRAIN_FRAMES && pending.length; frame++) {
      collect();
      if (pending.length) await nextFrame(signal);
    }
    collect();

    // Keep every row on the same clock, including when a GPU queue stalls or becomes disjoint.
    const timingKind = gpuValid && rows.every((row) => row.gpu.length >= MIN_GPU_SAMPLES) ? 'gpu-query' : 'frame-interval';
    const results = rows.map((row): BenchmarkRow => {
      const samples = (timingKind === 'gpu-query' ? row.gpu : row.intervals).sort((a, b) => a - b);
      if (!row.stats || samples.length === 0) throw new Error('A forest benchmark row has no samples.');
      return {
        ...row.stats, method: row.method, elevationDeg: row.elevationDeg, timingKind,
        sampleCount: samples.length, medianMs: percentile(samples, 0.5), p95Ms: percentile(samples, 0.95),
      };
    });
    options.onProgress(1);
    signal.throwIfAborted();
    return { species, treeCount, lodThresholdPx, blend, parallax, frustumCulled: true, ...identity, timingKind, rows: results };
  } finally {
    signal.removeEventListener('abort', releaseQueries);
    releaseQueries();
  }
}
