import { Vector3 } from 'three';
import { CARD_SHAPE, decodeShapes, FALLBACK_SHAPES } from '../src/core/cutout-layout';
import { geometryCardBasis, hemiOctaBasis, horizonRowSegment, isOverheadPoleTri, octUVToDir, selectCutoutRow, selectViewTriangle, uprightCardBasis } from '../src/core/octahedral';
import {
  ATLAS_CELLS, ATLAS_SIZE, CUTOUT_FALLBACK, CUTOUT_HORIZON_TIER_ROWS, CUTOUT_LUT_WIDTH, CUTOUT_MIN_SIN, CUTOUT_UPPER_ROWS, MAX_PARALLAX_SHIFT,
  TILE_GUTTER, TILE_SIZE, type CutoutPolygon,
} from '../src/core/types';

const size = 256;
const cardRadius = (1 - 2 * TILE_GUTTER / TILE_SIZE) / 1.03;
const methods = ['tangram', 'far1', 'star', 'strips'] as const;
const distances = [2.35, 4, 7.35, 50, Infinity];

function atlasSample(atlas: Uint8Array, x: number, y: number, u: number, v: number) {
  const coord = (a: number) => Math.min(TILE_SIZE - TILE_GUTTER, Math.max(TILE_GUTTER, a * TILE_SIZE)) - 0.5;
  const sx = coord(u), sy = coord(v);
  const ix = Math.floor(sx), iy = Math.floor(sy);
  const a = sx - ix, b = sy - iy;
  const i = ((y * TILE_SIZE + iy) * ATLAS_SIZE + x * TILE_SIZE + ix) * 4 + 3;
  const j = i + ATLAS_SIZE * 4;
  return ((1 - a) * atlas[i] + a * atlas[i + 4]) * (1 - b) + ((1 - a) * atlas[j] + a * atlas[j + 4]) * b;
}

function inside(poly: CutoutPolygon, x: number, y: number) {
  for (let i = 0; i < poly.length; i++) {
    const [a, b] = poly[i], [c, d] = poly[(i + 1) % poly.length];
    if ((c - a) * (y - b) - (d - b) * (x - a) < -1e-10) return false;
  }
  return true;
}

function direction(azimuth: number, elevation: number) {
  const a = azimuth * Math.PI / 180, b = elevation * Math.PI / 180;
  return new Vector3(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b));
}

export function denseHoldout(bytes: Uint8Array, albedo: Uint8Array, depth: Uint8Array) {
  const directions = [direction(15, 15), direction(15, 85), direction(15, 0), direction(91, 89.99), direction(0, 90)];
  for (const elevation of [1, 8, 24, 45, 70, 85]) {
    for (const azimuth of [11, 87, 173, 263, 337]) directions.push(direction(azimuth + elevation * 0.9, elevation));
  }
  const poses = directions.flatMap(dir => distances.map(distance => ({ dir, distance })));
  for (let i = 0; i < CUTOUT_HORIZON_TIER_ROWS; i++) {
    const { start, end } = horizonRowSegment(CUTOUT_UPPER_ROWS + i);
    for (const [t, sin] of [[0, -0.2049], [0.5, -0.12], [1, -0.000001]]) {
      const { x: u, y: v } = start.clone().lerp(end, t);
      const dir = new Vector3(u - v, 0, u + v - 1).normalize().multiplyScalar(Math.sqrt(1 - sin ** 2)).setY(sin);
      for (const distance of [2.35, 5.99, 6, 8, Infinity]) poses.push({ dir, distance });
    }
  }
  poses.push({ dir: direction(15, -12), distance: 4 }, { dir: direction(161, -20), distance: Infinity },
    { dir: direction(33, 2), distance: 0.30 });
  const counts = { testedViews: 0, totalOpaqueReferencePx: 0, tangram6CutoffPx: 0,
    tangramFar1CutoffPx: 0, star16CutoffPx: 0, strips16CutoffPx: 0 };
  const misses = [0, 0, 0, 0];
  for (const { dir, distance } of poses) {
    const view = selectViewTriangle(dir);
    const selected = selectCutoutRow(view, dir, distance);
    const pole = isOverheadPoleTri(view.triIndex);
    const forward = dir.clone().setY(Math.max(0, dir.y)).normalize();
    const { right, up } = uprightCardBasis(forward);
    const cutout = geometryCardBasis(view.triIndex, forward);
    const origin = Number.isFinite(distance) ? dir.clone().multiplyScalar(distance * cardRadius) : dir;
    const inverseDist = Number.isFinite(distance) ? 1 : 0;
    const shapes = selected === CUTOUT_FALLBACK ? FALLBACK_SHAPES
      : decodeShapes(bytes.subarray(selected * CUTOUT_LUT_WIDTH * 4), pole);
    const frame = view.frameCoords.map(([x, y]) => {
      const basis = hemiOctaBasis(octUVToDir(x / ATLAS_CELLS, y / ATLAS_CELLS));
      const project = (v: Vector3) => [v.dot(right), v.dot(up), v.dot(origin)];
      return { x, y, f: project(basis.forward), r: project(basis.right), u: project(basis.up) };
    });
    const dominant = view.weights.indexOf(Math.max(...view.weights));
    const apply = (shift: number) => Math.max(-MAX_PARALLAX_SHIFT, Math.min(MAX_PARALLAX_SHIFT, shift));
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size, v = (y + 0.5) / size;
      const px = 2 * u - 1, py = 2 * v - 1;
      let blend = 0, shiftedBlend = 0, nearest = 0, shiftedNearest = 0;
      for (let i = 0; i < frame.length; i++) {
        const { x, y, f, r, u } = frame[i];
        const h = px * f[0] + py * f[1], w = px * r[0] + py * r[1], t = px * u[0] + py * u[1];
        const norm = 0.5 / Math.max(f[2] - h * inverseDist, 0.15);
        const dx = (r[2] - w * inverseDist) * norm, dy = (u[2] - t * inverseDist) * norm;
        const s0 = 0.5 + 0.5 * w - dx * h, t0 = 0.5 + 0.5 * t - dy * h;
        if (s0 < 0 || s0 > 1 || t0 < 0 || t0 > 1) continue;
        const plain = atlasSample(albedo, x, y, s0, t0);
        const z = 2 * atlasSample(depth, x, y, s0, t0) / 255 - 1;
        const s1 = s0 + apply(dx * z), t1 = t0 + apply(dy * z);
        const shifted = s1 >= 0 && s1 <= 1 && t1 >= 0 && t1 <= 1 ? atlasSample(albedo, x, y, s1, t1) : 0;
        blend += view.weights[i] * plain;
        shiftedBlend += view.weights[i] * shifted;
        if (i === dominant) { nearest = plain; shiftedNearest = shifted; }
      }
      const hits = Number(blend >= 2.55) + Number(shiftedBlend >= 2.55)
        + Number(nearest >= 127.5) + Number(shiftedNearest >= 127.5);
      if (!hits) continue;
      counts.totalOpaqueReferencePx += hits;
      const inPoleBasis = pole && selected !== CUTOUT_FALLBACK;
      const a = inPoleBasis ? 0.5 + 0.5 * (px * right.dot(cutout.right) + py * up.dot(cutout.right)) : u;
      const b = inPoleBasis ? 0.5 + 0.5 * (px * right.dot(cutout.up) + py * up.dot(cutout.up)) : v;
      for (let i = 0; i < methods.length; i++) {
        const geometry = shapes[methods[i]];
        if (geometry !== CARD_SHAPE && !geometry.some(poly => inside(poly, a, b))) misses[i] += hits;
      }
    }
    counts.testedViews += 4;
  }
  [counts.tangram6CutoffPx, counts.tangramFar1CutoffPx, counts.star16CutoffPx, counts.strips16CutoffPx] = misses;
  if (misses.some(Boolean)) throw Error(`Dense holdout lost reference pixels: ${JSON.stringify(counts)}`);
  return counts;
}
