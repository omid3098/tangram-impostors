import type { Vector3 } from 'three';
import { decodeTangramTriangles, type CutoutTriangle } from '../core/cutout-layout';
import { hemiOctaBasis, isHemiBasisRow, octUVToDir, uprightCardBasis } from '../core/octahedral';
import {
  A2C_ALPHA_MIN, ALPHA_CUTOFF, ATLAS_CELLS, ATLAS_GRID, ATLAS_SIZE, CUTOUT_LUT_WIDTH, MAX_PARALLAX_SHIFT,
  TILE_GUTTER, TILE_SIZE, type EngineController, type EngineState, type LanguageId, type ThemeId, type TreeAsset, type ViewSelection,
} from '../core/types';

type Point = [number, number];
type Triangle = CutoutTriangle;
export type DiagnosticCanvases = Parameters<EngineController['attachDiagnostics']>[0];

const atlasOverviews = new WeakMap<TreeAsset, HTMLCanvasElement>();
const diagnosticColors = {
  dark: { background: '#111622', grid: '#63748a', text: '#cbd5e1', edge: '#46e5a5', marker: '#e5fff2' },
  light: { background: '#f1f5f9', grid: '#8394a9', text: '#334155', edge: '#007252', marker: '#005b43' },
};

function cutoutTriangles(asset: TreeAsset, index: number, method: EngineState['singleMethod']): Triangle[] {
  if (method === 'mesh') return [];
  if (method === 'tangram' && asset.cutoutRows[index].valid) {
    const bytes = asset.cutoutLut.image.data as Uint8Array;
    return decodeTangramTriangles(bytes.subarray(index * CUTOUT_LUT_WIDTH * 4));
  }
  return asset.cutoutRows[index].shapes[method].flatMap(([a, b, c, d]): Triangle[] =>
    d ? [[a, b, c], [a, c, d]] : [[a, b, c]]);
}

function atlasOverview(asset: TreeAsset): HTMLCanvasElement {
  const cached = atlasOverviews.get(asset);
  if (cached) return cached;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = ATLAS_SIZE;
  const context = canvas.getContext('2d')!;
  const image = context.createImageData(ATLAS_SIZE, ATLAS_SIZE);
  const rowBytes = ATLAS_SIZE * 4;
  for (let row = 0; row < ATLAS_SIZE; row++) {
    image.data.set(asset.albedoBytes.subarray(row * rowBytes, (row + 1) * rowBytes), (ATLAS_SIZE - row - 1) * rowBytes);
  }
  for (let pixel = 0; pixel < image.data.length; pixel += 4) {
    image.data[pixel] = srgb[image.data[pixel]];
    image.data[pixel + 1] = srgb[image.data[pixel + 1]];
    image.data[pixel + 2] = srgb[image.data[pixel + 2]];
  }
  context.putImageData(image, 0, 0);
  const overview = document.createElement('canvas');
  overview.width = overview.height = ATLAS_GRID * 64;
  const overviewContext = overview.getContext('2d')!;
  overviewContext.imageSmoothingQuality = 'high';
  overviewContext.drawImage(canvas, 0, 0, overview.width, overview.height);
  atlasOverviews.set(asset, overview);
  return overview;
}

const srgb = Uint8ClampedArray.from({ length: 256 }, (_, byte) => {
  const value = byte / 255;
  return 255 * (value < 0.0031308 ? 12.92 * value : 1.055 * value ** (1 / 2.4) - 0.055);
});

const persianNumber = new Intl.NumberFormat('fa-IR', { useGrouping: false, maximumFractionDigits: 0 });
const persianDegrees = (angle: number) => `\u2066${persianNumber.format(angle)}°\u2069`;

function drawAtlas(context: CanvasRenderingContext2D, atlas: HTMLCanvasElement, view: ViewSelection, theme: ThemeId, language: LanguageId) {
  const { width, height } = context.canvas;
  const colors = diagnosticColors[theme];
  context.fillStyle = colors.background;
  context.fillRect(0, 0, width, height);
  context.direction = language === 'fa' ? 'rtl' : 'ltr';
  context.font = language === 'fa' ? '12px Vazirmatn, system-ui, sans-serif' : '12px system-ui, sans-serif';
  const azimuth = Math.round(view.azimuthDeg) % 360;
  const elevation = Math.round(view.elevationDeg);
  const azimuthLabel = language === 'fa' ? `${persianDegrees(azimuth)} افقی` : `${azimuth}° az`;
  const elevationLabel = language === 'fa' ? `${persianDegrees(elevation)} ارتفاع` : `${elevation}° el`;
  const label = `${azimuthLabel}${language === 'fa' ? '،' : ','} ${elevationLabel}`;
  const wraps = context.measureText(label).width > width - 8;
  const footerHeight = wraps ? 34 : 20;
  const size = Math.max(0, Math.min(width - 8, height - footerHeight - 3));
  if (size === 0) return;
  const x = (width - size) / 2;
  const y = (height - footerHeight - size) / 2;
  const cell = size / ATLAS_GRID;
  const center = ([u, v]: Point): Point => [x + (u + 0.5) * cell, y + (ATLAS_GRID - v - 0.5) * cell];
  context.drawImage(atlas, x, y, size, size);
  context.beginPath();
  for (let line = 0; line <= ATLAS_GRID; line++) {
    context.moveTo(x + line * cell, y);
    context.lineTo(x + line * cell, y + size);
    context.moveTo(x, y + line * cell);
    context.lineTo(x + size, y + line * cell);
  }
  context.lineWidth = 1;
  context.strokeStyle = colors.grid;
  context.stroke();
  context.beginPath();
  const [a, b, c] = view.frameCoords.map(center);
  context.moveTo(...a);
  context.lineTo(...b);
  context.lineTo(...c);
  context.closePath();
  context.fillStyle = '#46e5a535';
  context.fill();
  context.strokeStyle = colors.edge;
  context.lineWidth = 1.75;
  context.stroke();
  context.beginPath();
  context.arc(...center([view.gridU, view.gridV]), Math.max(2, cell * 0.15), 0, Math.PI * 2);
  context.fillStyle = colors.marker;
  context.fill();
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillStyle = colors.text;
  if (wraps) context.fillText(azimuthLabel, width / 2, height - 23);
  context.fillText(wraps ? elevationLabel : label, width / 2, height - 9);
}

function drawReference(
  asset: TreeAsset,
  view: ViewSelection,
  state: EngineState,
  eye: Vector3,
  msaa: boolean,
  { right: cardRight, up: cardUp }: ReturnType<typeof uprightCardBasis>,
  silhouette: CanvasRenderingContext2D | null,
  mask: CanvasRenderingContext2D | null,
) {
  const dominant = view.weights.indexOf(Math.max(...view.weights));
  const weights = state.blend ? view.weights : view.weights.map((_, index) => Number(index === dominant));
  const frames = view.frameCoords.map(([u, v], i) => {
    const { forward, right, up } = hemiOctaBasis(octUVToDir(u / ATLAS_CELLS, v / ATLAS_CELLS));
    const project = (axis: Vector3) => ({
      eye: eye.dot(axis), x: cardRight.dot(axis), y: cardUp.dot(axis),
    });
    return {
      baseX: u * TILE_SIZE, baseY: v * TILE_SIZE, weight: weights[i],
      forward: project(forward), right: project(right), up: project(up),
    };
  }).filter((frame) => frame.weight > 0);
  const color = silhouette?.createImageData(TILE_SIZE, TILE_SIZE);
  const opaque = mask?.createImageData(TILE_SIZE, TILE_SIZE);
  const tilePixel = (uv: number) => Math.max(TILE_GUTTER, Math.min(TILE_SIZE - TILE_GUTTER, uv * TILE_SIZE)) - 0.5;
  const clampOffset = (shift: number) => Math.max(-MAX_PARALLAX_SHIFT, Math.min(MAX_PARALLAX_SHIFT, shift));
  const bytes = asset.albedoBytes;
  const depthBytes = asset.normalDepthBytes;
  const stride = ATLAS_SIZE * 4;
  let visible = 0;
  const step = color || opaque ? 1 : 4;
  for (let y = 0; y < TILE_SIZE; y += step) {
    for (let x = 0; x < TILE_SIZE; x += step) {
      const cardX = 2 * (x + 0.5) / TILE_SIZE - 1;
      const cardY = 2 * (y + 0.5) / TILE_SIZE - 1;
      let a = 0;
      let r = 0;
      let g = 0;
      let b = 0;
      for (const { baseX, baseY, weight, forward, right, up } of frames) {
        const pForward = cardX * forward.x + cardY * forward.y;
        const pRight = cardX * right.x + cardY * right.y;
        const pUp = cardX * up.x + cardY * up.y;
        const invL = 1 / Math.max(forward.eye - pForward, 0.15);
        const shiftX = 0.5 * (right.eye - pRight) * invL;
        const shiftY = 0.5 * (up.eye - pUp) * invL;
        let u = 0.5 + 0.5 * pRight - shiftX * pForward;
        let v = 0.5 + 0.5 * pUp - shiftY * pForward;
        if (u < 0 || u > 1 || v < 0 || v > 1) continue;
        if (state.parallax) {
          const px = tilePixel(u);
          const py = tilePixel(v);
          const pixel = ((baseY + Math.floor(py)) * ATLAS_SIZE + baseX + Math.floor(px)) * 4;
          const depth = bilinear(depthBytes, pixel + 3, stride, px % 1, py % 1) / 255 * 2 - 1;
          u += clampOffset(shiftX * depth);
          v += clampOffset(shiftY * depth);
          if (u < 0 || u > 1 || v < 0 || v > 1) continue;
        }
        const px = tilePixel(u);
        const py = tilePixel(v);
        const ix = Math.floor(px);
        const iy = Math.floor(py);
        const fx = px - ix;
        const fy = py - iy;
        const pixel = ((baseY + iy) * ATLAS_SIZE + baseX + ix) * 4;
        const coverage = bilinear(bytes, pixel + 3, stride, fx, fy) / 255 * weight;
        a += coverage;
        if (color) {
          r += bilinear(bytes, pixel, stride, fx, fy) * coverage;
          g += bilinear(bytes, pixel + 1, stride, fx, fy) * coverage;
          b += bilinear(bytes, pixel + 2, stride, fx, fy) * coverage;
        }
      }
      const t = Math.max(0, Math.min(1, (a - A2C_ALPHA_MIN) / (0.63 - A2C_ALPHA_MIN)));
      const alpha = state.blend && msaa ? Math.round(255 * t * t * (3 - 2 * t)) : a >= ALPHA_CUTOFF ? 255 : 0;
      if (!alpha) continue;
      visible += alpha / 255;
      const p = ((TILE_SIZE - y - 1) * TILE_SIZE + x) * 4;
      if (color) {
        color.data[p] = srgb[Math.round(r / a)];
        color.data[p + 1] = srgb[Math.round(g / a)];
        color.data[p + 2] = srgb[Math.round(b / a)];
        color.data[p + 3] = alpha;
      }
      if (opaque) {
        opaque.data[p] = 46;
        opaque.data[p + 1] = 195;
        opaque.data[p + 2] = 129;
        opaque.data[p + 3] = alpha;
      }
    }
  }
  if (color) silhouette!.putImageData(color, 0, 0);
  if (opaque) mask!.putImageData(opaque, 0, 0);
  return 100 * visible / (TILE_SIZE / step) ** 2;
}

function bilinear(bytes: Uint8Array, p: number, stride: number, fx: number, fy: number) {
  const bottom = bytes[p] + (bytes[p + 4] - bytes[p]) * fx;
  const top = bytes[p + stride] + (bytes[p + stride + 4] - bytes[p + stride]) * fx;
  return bottom + (top - bottom) * fy;
}

function drawCutout(context: CanvasRenderingContext2D, image: HTMLCanvasElement, triangles: Triangle[], waste: boolean, theme: ThemeId) {
  const { width, height } = context.canvas;
  const colors = diagnosticColors[theme];
  context.fillStyle = colors.background;
  context.fillRect(0, 0, width, height);
  const extent = Math.max(0.62, ...triangles.flatMap((tri) => tri.map(([u, v]) => Math.max(Math.abs(u - 0.5), Math.abs(v - 0.5)) + 0.04)));
  const size = Math.min(width, height) / (extent * 2);
  const point = ([u, v]: Point): Point => [width / 2 + (u - 0.5) * size, height / 2 + (0.5 - v) * size];
  const [left, top] = point([0, 1]);
  const path = new Path2D();
  for (const [a, b, c] of triangles) {
    const cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (cross === 0) continue;
    path.moveTo(...point(a));
    path.lineTo(...point(cross > 0 ? b : c));
    path.lineTo(...point(cross > 0 ? c : b));
    path.closePath();
  }
  context.save();
  if (waste && triangles.length) {
    context.fillStyle = '#e89a60';
    context.fill(path);
    context.clip(path);
  }
  context.imageSmoothingEnabled = !waste;
  context.drawImage(image, left, top, size, size);
  context.restore();
  if (!waste && triangles.length) {
    context.lineJoin = 'round';
    context.strokeStyle = colors.background;
    context.lineWidth = 3.2;
    context.stroke(path);
    context.strokeStyle = colors.edge;
    context.lineWidth = 1.3;
    context.stroke(path);
  }
}

export function createDiagnostics(canvases: DiagnosticCanvases) {
  const atlasContext = canvases.atlas.getContext('2d');
  const cutoutContext = canvases.cutout?.getContext('2d');
  const wasteContext = canvases.waste.getContext('2d');
  const silhouette = document.createElement('canvas');
  const mask = document.createElement('canvas');
  silhouette.width = silhouette.height = mask.width = mask.height = TILE_SIZE;
  const silhouetteContext = cutoutContext ? silhouette.getContext('2d') : null;
  const maskContext = wasteContext ? mask.getContext('2d') : null;
  return {
    draw(asset: TreeAsset, view: ViewSelection, row: number, state: EngineState, method: EngineState['singleMethod'], position: Vector3, theme: ThemeId, language: LanguageId, msaa: boolean) {
      if (atlasContext) drawAtlas(atlasContext, atlasOverview(asset), view, theme, language);
      const eye = position.clone().divideScalar(asset.cardHalfExtent);
      const n = eye.clone().setY(Math.max(0, eye.y)).normalize();
      if (!n.lengthSq()) n.set(0, 0, 1);
      const upright = uprightCardBasis(n);
      let triangles = cutoutTriangles(asset, row, method);
      if (triangles.length && method !== 'card' && asset.cutoutRows[row].valid && isHemiBasisRow(row)) {
        const { right, up } = hemiOctaBasis(n);
        const xx = right.dot(upright.right), xy = up.dot(upright.right);
        const yx = right.dot(upright.up), yy = up.dot(upright.up);
        const project = ([u, v]: Point): Point => [
          0.5 + (u - 0.5) * xx + (v - 0.5) * xy,
          0.5 + (u - 0.5) * yx + (v - 0.5) * yy,
        ];
        triangles = triangles.map(([a, b, c]) => [project(a), project(b), project(c)]);
      }
      const treeFill = drawReference(asset, view, state, eye, msaa, upright, silhouetteContext, maskContext);
      if (cutoutContext) drawCutout(cutoutContext, silhouette, triangles, false, theme);
      if (wasteContext) drawCutout(wasteContext, mask, triangles, true, theme);
      return treeFill;
    },
  };
}
