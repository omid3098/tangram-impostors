import * as THREE from 'three';
import { bleedAtlasEdges, cutoutRowView, hemiOctaBasis, horizonRowSegment, isOverheadPoleTri, octUVToDir, uprightCardBasis } from '../src/core/octahedral';
import { BAND_SCALE, CERT_SIZE, CERT_TILE_SIZE, decodeShapes, FAR_OFFSET, FAR_SCALE, polygonArea, STAR_AXES, STAR_OFFSET, stripHeight, STRIPS_OFFSET } from '../src/core/cutout-layout';
import {
  ATLAS_CELLS, ATLAS_CERT_BLOCK, ATLAS_GRID, ATLAS_SIZE, CUTOUT_CELLS, CUTOUT_FAR, CUTOUT_NEAR, CUTOUT_LUT_WIDTH,
  CUTOUT_MIN_SIN, CUTOUT_ROW_COUNT, CUTOUT_TRI_COUNT, CUTOUT_UPPER_ROWS, CUTOUT_VIEW_EPSILON, MAX_PARALLAX_SHIFT,
  STAR_RADIUS_UV, STAR_RAYS, STRIPS_ROWS, TANGRAM_BAND_MIN,
  TANGRAM_FAR_MAX, TANGRAM_FAR_MIN, TILE_GUTTER, TILE_SIZE, type CutoutPoint as Point, type CutoutPolygon as Polygon, type SpeciesId,
} from '../src/core/types';
import { createProceduralTree } from '../src/core/trees';
import { referenceDepth } from './cutout-reference-depth';
import { denseHoldout } from './cutout-holdout';

type Range = [number, number];
type Weights = [number, number, number];
type Basis = ReturnType<typeof uprightCardBasis>;
const guard = 0.00002;
const blendCutoff = 0.01 * 255 - 0.002;
const radiusInCard = (1 - 2 * TILE_GUTTER / TILE_SIZE) / 1.03;
const frameBases = Array.from({ length: ATLAS_GRID ** 2 }, (_, i) =>
  hemiOctaBasis(octUVToDir((i % ATLAS_GRID) / ATLAS_CELLS, Math.floor(i / ATLAS_GRID) / ATLAS_CELLS)));
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const byte = (x: number) => clamp(Math.round(x), 0, 255);
const tau = 2 * Math.PI;
const farScale = FAR_SCALE;
const cross = (a: Point, b: Point, p: Point) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);

function cpuBakeAtlases(species: SpeciesId) {
  const { group, radius } = createProceduralTree(species);
  const mesh = group.children[0] as THREE.Mesh;
  const pos = mesh.geometry.getAttribute('position').array;
  const cardHalfExtent = radius * (TILE_SIZE / (TILE_SIZE - 2 * TILE_GUTTER)) * 1.03;
  const albedoBytes = new Uint8Array(ATLAS_SIZE * ATLAS_SIZE * 4);
  const normalDepthBytes = new Uint8Array(ATLAS_SIZE * ATLAS_SIZE * 4);
  for (let i = 0; i < normalDepthBytes.length; i += 4) {
    normalDepthBytes[i] = 128; normalDepthBytes[i + 1] = 128; normalDepthBytes[i + 2] = 255; normalDepthBytes[i + 3] = 128;
  }
  const zbuf = new Float32Array(TILE_SIZE * TILE_SIZE);
  const numTris = pos.length / 9;

  for (let gy = 0; gy < ATLAS_GRID; gy++) {
    for (let gx = 0; gx < ATLAS_GRID; gx++) {
      zbuf.fill(-Infinity);
      const { forward, right, up } = hemiOctaBasis(octUVToDir(gx / ATLAS_CELLS, gy / ATLAS_CELLS));
      const fx = forward.x, fy = forward.y, fz = forward.z;
      const rx = right.x, ry = right.y, rz = right.z;
      const ux = up.x, uy = up.y, uz = up.z;
      const invHalf = 1 / cardHalfExtent;
      const halfT = TILE_SIZE * 0.5;
      const tx0 = gx * TILE_SIZE, ty0 = gy * TILE_SIZE;
      const minC = TILE_GUTTER, maxC = TILE_SIZE - TILE_GUTTER - 1;

      for (let t = 0; t < numTris; t++) {
        const b = t * 9;
        const ax = pos[b], ay = pos[b + 1], az = pos[b + 2];
        const bx = pos[b + 3], by = pos[b + 4], bz = pos[b + 5];
        const cx = pos[b + 6], cy = pos[b + 7], cz = pos[b + 8];
        const sx0 = ((ax * rx + ay * ry + az * rz) * invHalf + 1) * halfT;
        const sy0 = ((ax * ux + ay * uy + az * uz) * invHalf + 1) * halfT;
        const sz0 = (ax * fx + ay * fy + az * fz) * invHalf;
        const sx1 = ((bx * rx + by * ry + bz * rz) * invHalf + 1) * halfT;
        const sy1 = ((bx * ux + by * uy + bz * uz) * invHalf + 1) * halfT;
        const sz1 = (bx * fx + by * fy + bz * fz) * invHalf;
        const sx2 = ((cx * rx + cy * ry + cz * rz) * invHalf + 1) * halfT;
        const sy2 = ((cx * ux + cy * uy + cz * uz) * invHalf + 1) * halfT;
        const sz2 = (cx * fx + cy * fy + cz * fz) * invHalf;

        let x0 = Math.max(minC, Math.floor(Math.min(sx0, sx1, sx2)));
        let x1 = Math.min(maxC, Math.floor(Math.max(sx0, sx1, sx2)));
        let y0 = Math.max(minC, Math.floor(Math.min(sy0, sy1, sy2)));
        let y1 = Math.min(maxC, Math.floor(Math.max(sy0, sy1, sy2)));
        if (x0 > x1 || y0 > y1) continue;
        const denom = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
        if (Math.abs(denom) < 1e-10) continue;
        const invD = 1 / denom;

        for (let py = y0; py <= y1; py++) {
          const cyP = py + 0.5;
          for (let px = x0; px <= x1; px++) {
            const cxP = px + 0.5;
            const w1 = ((cxP - sx0) * (sy2 - sy0) - (cyP - sy0) * (sx2 - sx0)) * invD;
            const w2 = ((sx1 - sx0) * (cyP - sy0) - (sy1 - sy0) * (cxP - sx0)) * invD;
            const w0 = 1 - w1 - w2;
            if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
            const z = w0 * sz0 + w1 * sz1 + w2 * sz2;
            const zi = py * TILE_SIZE + px;
            if (z > zbuf[zi]) {
              zbuf[zi] = z;
              const adr = ((ty0 + py) * ATLAS_SIZE + (tx0 + px)) * 4;
              albedoBytes[adr + 3] = 255;
              normalDepthBytes[adr + 3] = Math.max(0, Math.min(255, Math.round((0.5 + 0.5 * z) * 255)));
            }
          }
        }
      }
    }
  }
  bleedAtlasEdges(albedoBytes, normalDepthBytes);
  return { albedoBytes, normalDepthBytes };
}

function multiply(a: Range, b: Range): Range {
  const x = a[0] * b[0], y = a[0] * b[1], z = a[1] * b[0], w = a[1] * b[1];
  return [Math.min(x, y, z, w), Math.max(x, y, z, w)];
}

function subtract(a: Range, b: Range): Range {
  return [a[0] - b[1], a[1] - b[0]];
}

function divide(a: Range, b: Range): Range {
  return multiply(a, [1 / b[1], 1 / b[0]]);
}

type Cone = { corners: THREE.Vector3[]; minLength: number };

function cone(corners: THREE.Vector3[]): Cone {
  const center = corners.reduce((sum, p) => sum.add(p), new THREE.Vector3()).normalize();
  return { corners, minLength: Math.min(...corners.map(p => p.dot(center))) };
}

// Project the normalized convex cone. The common separating plane bounds its length from below.
function coneDot(cone: Cone, f: THREE.Vector3): Range {
  if (cone.minLength < 1e-8) return [-f.length(), f.length()];
  const values = cone.corners.map(p => p.dot(f));
  const lo = Math.min(...values), hi = Math.max(...values), length = f.length();
  return [Math.max(-length, Math.min(lo, lo / cone.minLength)), Math.min(length, Math.max(hi, hi / cone.minLength))];
}

type Axis = { r: Range; u: Range; e: Range };
type Projection = { r: Axis; u: Axis; f: Axis; x: [Range, Range]; y: [Range, Range]; keys?: number[][]; error: number; perspective?: true };
type Pose = { weights: Weights[]; maxWeights: number[]; frames: Projection[]; clips?: [Axis, Axis]; eye: Range; children: Pose[] };
const unitX = new THREE.Vector3(1, 0, 0), unitY = new THREE.Vector3(0, 1, 0), unitZ = new THREE.Vector3(0, 0, 1);

function viewDomain(row: number, frames: Basis[]): Pose {
  const view = cutoutRowView(row);
  const isPole = isOverheadPoleTri(view.triIndex);
  const corners = view.vertices.map(([u, v]) => new THREE.Vector3(u - v, 0, u + v - CUTOUT_CELLS));
  // Octahedral coordinates are affine on each side of the x/z folds. Their
  // intersections bound every normalized view vector in the subtriangle.
  const [a, b, c] = view.frameCoords;
  const det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
  const weightAt = ([u, v]: number[]) => {
    const x = u / 2 - a[0], y = v / 2 - a[1];
    const wb = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / det;
    const wc = ((b[0] - a[0]) * y - (b[1] - a[1]) * x) / det;
    return [1 - wb - wc, wb, wc] as Weights;
  };
  const maxInverseDistance = 1 / ((row < CUTOUT_TRI_COUNT ? CUTOUT_FAR : CUTOUT_NEAR) * radiusInCard);
  function make(vertices: Weights[], level: number): Pose {
    const points = vertices.map(weights => {
      const p = corners.reduce((sum, corner, i) => sum.addScaledVector(corner, weights[i]), new THREE.Vector3());
      p.y = Math.max(0, CUTOUT_CELLS - Math.abs(p.x) - Math.abs(p.z));
      return p;
    });
    const eyePoints = [...points];
    for (let i = 0; i < points.length; i++) {
      const a = points[i], b = points[(i + 1) % points.length];
      for (const key of ["x", "z"] as const) {
        if (a[key] * b[key] >= 0) continue;
        const p = a.clone().lerp(b, a[key] / (a[key] - b[key]));
        p.y = Math.max(0, CUTOUT_CELLS - Math.abs(p.x) - Math.abs(p.z));
        eyePoints.push(p);
      }
    }
    const eyeCone = cone(eyePoints.map(p => p.clone().normalize()));
    const horizontal = cone(points.filter(p => p.x || p.z).map(p => new THREE.Vector3(p.x, 0, p.z).normalize()));
    const el = coneDot(eyeCone, unitY);
    const cosEl: Range = [Math.sqrt(Math.max(0, 1 - el[1] ** 2)), Math.sqrt(Math.max(0, 1 - el[0] ** 2))];
    const ex = divide(coneDot(eyeCone, unitX), [1 + el[0], 1 + el[1]]);
    const ez = divide(coneDot(eyeCone, unitZ), [1 + el[0], 1 + el[1]]);
    const axis = (f: THREE.Vector3): Axis => {
      const e = coneDot(eyeCone, f);
      if (isPole) {
        const along: Range = [e[0] + f.y, e[1] + f.y];
        const rx = multiply(ex, along), uz = multiply(ez, along);
        return { r: [f.x - rx[1], f.x - rx[0]], u: [uz[0] - f.z, uz[1] - f.z], e };
      }
      const r = coneDot(horizontal, new THREE.Vector3(-f.z, 0, f.x));
      const u = subtract(multiply(cosEl, [f.y, f.y]), multiply(el, coneDot(horizontal, new THREE.Vector3(f.x, 0, f.z))));
      return { r, u, e };
    };
    const az = horizontal.corners.map(p => Math.atan2(p.x, p.z));
    for (let i = 1; i < az.length; i++) az[i] = az[0] + Math.atan2(Math.sin(az[i] - az[0]), Math.cos(az[i] - az[0]));
    const az0 = Math.min(...az), az1 = Math.max(...az), el0 = Math.asin(el[0]), el1 = Math.asin(el[1]);
    const error = ((az1 - az0) ** 2 + (el1 - el0) ** 2) / 8;
    const keys: Basis[] = [];
    if (!isPole) for (const a of [az0, az1]) for (const b of [el0, el1]) {
      keys.push(uprightCardBasis(new THREE.Vector3(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b))));
    }
    const projection = (basis: Basis): Projection => {
      const r = axis(basis.right), u = axis(basis.up), f = axis(basis.forward);
      // The 2x2 determinants of the two orthonormal bases reduce to their
      // complementary dot products. Keep the shared eye terms correlated.
      const xr: Range = [...u.u], yr: Range = [-r.u[1], -r.u[0]];
      return { r, u, f, x: [xr, [-u.r[1], -u.r[0]]], y: [yr, r.r], error,
        keys: keys.length ? keys.map(p => [p.forward.dot(basis.forward), p.right.dot(basis.forward), p.up.dot(basis.forward),
          p.up.dot(basis.up), -p.right.dot(basis.up), -p.up.dot(basis.right), p.right.dot(basis.right),
          p.forward.dot(basis.right), p.forward.dot(basis.up), p.right.dot(basis.right), p.up.dot(basis.right),
          p.right.dot(basis.up), p.up.dot(basis.up)]) : undefined };
    };
    let clips: Pose['clips'];
    if (isPole && cosEl[0] > 0.0001) {
      // The reference square remains upright even though pole geometry uses the atlas basis.
      const hx = coneDot(horizontal, unitX), hz = coneDot(horizontal, unitZ);
      const worldX = axis(unitX), worldY = axis(unitY), worldZ = axis(unitZ);
      const combine = (x: Range, y: Range, z: Range): Axis => {
        const dot = (key: 'r' | 'u'): Range => {
          const a = multiply(worldX[key], x), b = multiply(worldY[key], y), c = multiply(worldZ[key], z);
          return [a[0] + b[0] + c[0], a[1] + b[1] + c[1]];
        };
        return { r: dot('r'), u: dot('u'), e: [0, 0] };
      };
      clips = [combine(hz, [0, 0], [-hx[1], -hx[0]]),
        combine(multiply([-el[1], -el[0]], hx), cosEl, multiply([-el[1], -el[0]], hz))];
    }
    const weights = vertices.map(w => [0, 1, 2].map(j =>
      w.reduce((sum, v, i) => sum + v * rootWeights[i][j], 0)) as Weights);
    const pose: Pose = {
      weights, maxWeights: [0, 1, 2].map(i => Math.max(...weights.map(w => w[i]))),
      frames: frames.map(projection), eye: [
        row < CUTOUT_TRI_COUNT ? 0 : 1 / (CUTOUT_FAR * radiusInCard), maxInverseDistance,
      ], clips, children: [],
    };
    if (level > 0) {
      const mid = (a: Weights, b: Weights): Weights => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
      const [a, b, c] = vertices, ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      pose.children = [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]].map(v => make(v, level - 1));
    }
    return pose;
  }
  const rootWeights = view.vertices.map(weightAt);
  return make([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 2);
}

function horizonDomain(row: number, frames: Basis[]): Pose {
  const { start, end, near } = horizonRowSegment(row);
  const { frameCoords } = cutoutRowView(row);
  // Enclose the Float32 tie margin on either side of a distance-tier boundary.
  const rounding = 2 * CUTOUT_VIEW_EPSILON;
  const eye: Range = [near ? 1 / ((CUTOUT_FAR + rounding) * radiusInCard) : 0,
    1 / (((near ? CUTOUT_NEAR : CUTOUT_FAR) - rounding) * radiusInCard)];
  const weightAt = (t: number) => {
    const u = (start.x + (end.x - start.x) * t) * ATLAS_CELLS;
    const v = (start.y + (end.y - start.y) * t) * ATLAS_CELLS;
    return frameCoords.map(([x, y]) => Math.max(0, 1 - Math.abs(u - x) - Math.abs(v - y))) as Weights;
  };
  function make(t0: number, t1: number, sin: Range, level: number): Pose {
    const horizontal = cone([t0, t1].map(t => {
      const { x: u, y: v } = start.clone().lerp(end, t);
      return new THREE.Vector3(u - v, 0, u + v - 1).normalize();
    }));
    const cos: Range = [Math.sqrt(1 - sin[0] ** 2), Math.sqrt(1 - sin[1] ** 2)];
    const along = (axis: THREE.Vector3) => coneDot(horizontal, new THREE.Vector3(axis.x, 0, axis.z));
    const across = (axis: THREE.Vector3) => coneDot(horizontal, new THREE.Vector3(-axis.z, 0, axis.x));
    const axis = (f: THREE.Vector3): Axis => {
      const h = multiply(cos, along(f)), y = multiply(sin, [f.y, f.y]);
      return { r: across(f), u: [f.y, f.y], e: [h[0] + y[0], h[1] + y[1]] };
    };
    const projection = (basis: Basis): Projection => {
      // With Q = E - kP, the k terms in (A·P)(F·Q) - (A·Q)(F·P) cancel.
      // Its remaining numerator is (A × F)·(P × E), with upright P and signed E.
      const coefficients = (a: THREE.Vector3): [Range, Range] => {
        const c = new THREE.Vector3().crossVectors(a, basis.forward);
        const h = multiply(cos, [-c.y, -c.y]), y = multiply(sin, along(c));
        return [[h[0] + y[0], h[1] + y[1]], multiply(cos, across(c))];
      };
      return { r: axis(basis.right), u: axis(basis.up), f: axis(basis.forward),
        x: coefficients(basis.right), y: coefficients(basis.up), error: 0, perspective: true };
    };
    const weights = [weightAt(t0), weightAt(t1)];
    const pose: Pose = {
      weights, maxWeights: [0, 1, 2].map(i => Math.max(weights[0][i], weights[1][i])),
      frames: frames.map(projection), eye, children: [],
    };
    if (level > 0) {
      const t = (t0 + t1) / 2, s = (sin[0] + sin[1]) / 2;
      pose.children = ([[sin[0], s], [s, sin[1]]] as Range[]).flatMap(el =>
        [make(t0, t, el, level - 1), make(t, t1, el, level - 1)]);
    }
    return pose;
  }
  return make(0, 1, [CUTOUT_MIN_SIN - rounding, 0], 2);
}

function productLow(a: number, b: number, c: number, d: number) {
  return Math.min(a * c, a * d, b * c, b * d);
}

function productHigh(a: number, b: number, c: number, d: number) {
  return Math.max(a * c, a * d, b * c, b * d);
}

function affineLow(rx: Range, uy: Range, x: number, X: number, y: number, Y: number) {
  return productLow(rx[0], rx[1], x, X) + productLow(uy[0], uy[1], y, Y);
}

function affineHigh(rx: Range, uy: Range, x: number, X: number, y: number, Y: number) {
  return productHigh(rx[0], rx[1], x, X) + productHigh(uy[0], uy[1], y, Y);
}

function frameAlpha(frame: Frame, p: Projection, x: number, X: number, y: number, Y: number, near: number, far: number) {
  const zr = p.f.r, zu = p.f.u;
  const z = affineLow(zr, zu, x, X, y, Y), Z = affineHigh(zr, zu, x, X, y, Y);
  const a = p.f.e[0] - productHigh(z, Z, near, far);
  const b = p.f.e[1] - productLow(z, Z, near, far);
  // A perspective ray is scaled by inverse distance. A shadow ray has unit length.
  const floor = near === 0 && !p.perspective ? 0.15 : 0.15 * far;
  const l = Math.max(a, 0.15 * near), L = Math.max(b, floor);
  if (l <= 0) return 255;
  const invL = 0.5 / L, invl = 0.5 / l;
  const x0 = affineLow(p.x[0], p.x[1], x, X, y, Y);
  const x1 = affineHigh(p.x[0], p.x[1], x, X, y, Y);
  const y0 = affineLow(p.y[0], p.y[1], x, X, y, Y);
  const y1 = affineHigh(p.y[0], p.y[1], x, X, y, Y);
  let u = 0.5 + x0 * (x0 < 0 ? invl : invL), U = 0.5 + x1 * (x1 > 0 ? invl : invL);
  let v = 0.5 + y0 * (y0 < 0 ? invl : invL), V = 0.5 + y1 * (y1 > 0 ? invl : invL);
  const floored = a < floor;
  let sxMin = -Infinity, sxMax = Infinity, syMin = -Infinity, syMax = Infinity;
  if (p.keys && !floored && X - x <= 0.125) {
    // All coefficient vectors share the same bilinear interpolation weights.
    // A positive fractional linear expression is bounded by the corner ratios.
    // The second derivatives of each basis vector in azimuth/elevation have norm <= 1.
    const m = (x + X) / 2, n = (y + Y) / 2, h = (X - x + Y - y) / 2;
    const dn = p.error * (Math.abs(m) + Math.abs(n));
    const dl = p.error + far * (dn + (1 + p.error) * h);
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    let r0 = Infinity, r1 = -Infinity, t0 = Infinity, t1 = -Infinity;
    for (const key of p.keys) {
      const z = m * key[1] + n * key[2];
      const du = key[3] * m + key[4] * n, dv = key[5] * m + key[6] * n;
      const rx = key[9] * m + key[10] * n, ry = key[11] * m + key[12] * n;
      const padU = dn + p.error * h + ((X - x) * Math.abs(key[3]) + (Y - y) * Math.abs(key[4])) / 2;
      const padV = dn + p.error * h + ((X - x) * Math.abs(key[5]) + (Y - y) * Math.abs(key[6])) / 2;
      for (let j = 0; j < 2; j++) {
        const k = j ? far : near;
        const low = key[0] - z * k - dl, high = key[0] - z * k + dl;
        if (low <= 0) { u0 = v0 = r0 = t0 = -Infinity; u1 = v1 = r1 = t1 = Infinity; break; }
        u0 = Math.min(u0, (du - padU) / (du < padU ? low : high));
        u1 = Math.max(u1, (du + padU) / (du > -padU ? low : high));
        v0 = Math.min(v0, (dv - padV) / (dv < padV ? low : high));
        v1 = Math.max(v1, (dv + padV) / (dv > -padV ? low : high));
        const rs = key[7] - k * rx, ts = key[8] - k * ry;
        r0 = Math.min(r0, (rs - dl) / (rs < dl ? low : high));
        r1 = Math.max(r1, (rs + dl) / (rs > -dl ? low : high));
        t0 = Math.min(t0, (ts - dl) / (ts < dl ? low : high));
        t1 = Math.max(t1, (ts + dl) / (ts > -dl ? low : high));
      }
    }
    u = Math.max(u, 0.5 + 0.5 * u0);
    U = Math.min(U, 0.5 + 0.5 * u1);
    v = Math.max(v, 0.5 + 0.5 * v0);
    V = Math.min(V, 0.5 + 0.5 * v1);
    sxMin = 0.5 * r0;
    sxMax = 0.5 * r1;
    syMin = 0.5 * t0;
    syMax = 0.5 * t1;
  }
  if (!floored && outsideTile(u, U, v, V)) return 0;
  let alpha = floored ? 0 : atlasRange(frame, u, U, v, V);
  if (alpha >= 255) return alpha;
  const px = affineLow(p.r.r, p.r.u, x, X, y, Y), PX = affineHigh(p.r.r, p.r.u, x, X, y, Y);
  const py = affineLow(p.u.r, p.u.u, x, X, y, Y), PY = affineHigh(p.u.r, p.u.u, x, X, y, Y);
  const sx0 = p.r.e[0] - productHigh(px, PX, near, far), sx1 = p.r.e[1] - productLow(px, PX, near, far);
  const sy0 = p.u.e[0] - productHigh(py, PY, near, far), sy1 = p.u.e[1] - productLow(py, PY, near, far);
  const sx = Math.max(sxMin, sx0 * (sx0 < 0 ? invl : invL)), SX = Math.min(sxMax, sx1 * (sx1 > 0 ? invl : invL));
  const sy = Math.max(syMin, sy0 * (sy0 < 0 ? invl : invL)), SY = Math.min(syMax, sy1 * (sy1 > 0 ? invl : invL));
  if (floored) {
    u = 0.5 + 0.5 * px - productHigh(sx, SX, z, Z);
    U = 0.5 + 0.5 * PX - productLow(sx, SX, z, Z);
    v = 0.5 + 0.5 * py - productHigh(sy, SY, z, Z);
    V = 0.5 + 0.5 * PY - productLow(sy, SY, z, Z);
    if (outsideTile(u, U, v, V)) return 0;
    alpha = atlasRange(frame, u, U, v, V);
    if (alpha >= 255) return alpha;
  }

  const depth = atlasRange(frame, u, U, v, V, true);
  const d = 2 * (depth >> 8) / 255 - 1 - guard, D = 2 * (depth & 255) / 255 - 1 + guard;
  const shift = MAX_PARALLAX_SHIFT;
  const cu = Math.max(u + clamp(productLow(sx, SX, d, D), -shift, shift),
    clamp(0.5 + 0.5 * px + productLow(sx, SX, d - Z, D - z), u - shift, u + shift));
  const CU = Math.min(U + clamp(productHigh(sx, SX, d, D), -shift, shift),
    clamp(0.5 + 0.5 * PX + productHigh(sx, SX, d - Z, D - z), U - shift, U + shift));
  const cv = Math.max(v + clamp(productLow(sy, SY, d, D), -shift, shift),
    clamp(0.5 + 0.5 * py + productLow(sy, SY, d - Z, D - z), v - shift, v + shift));
  const CV = Math.min(V + clamp(productHigh(sy, SY, d, D), -shift, shift),
    clamp(0.5 + 0.5 * PY + productHigh(sy, SY, d - Z, D - z), V - shift, V + shift));
  return outsideTile(cu, CU, cv, CV) ? alpha : Math.max(alpha, atlasRange(frame, cu, CU, cv, CV));
}

function outsideTile(u: number, U: number, v: number, V: number) {
  return U < -guard || u > 1 + guard || V < -guard || v > 1 + guard;
}

function possibleCoverage(frames: Frame[], pose: Pose, x: Range, y: Range, near: number, far: number) {
  const [xl, xh] = x, [yl, yh] = y;
  if (pose.clips?.some(a => affineHigh(a.r, a.u, xl, xh, yl, yh) < -1 - guard
    || affineLow(a.r, a.u, xl, xh, yl, yh) > 1 + guard)) return false;
  const a = frameAlpha(frames[0], pose.frames[0], xl, xh, yl, yh, near, far);
  if (a * (pose.maxWeights[0] + guard) >= blendCutoff) return true;
  const b = frameAlpha(frames[1], pose.frames[1], xl, xh, yl, yh, near, far);
  if (b * (pose.maxWeights[1] + guard) >= blendCutoff) return true;
  const c = frameAlpha(frames[2], pose.frames[2], xl, xh, yl, yh, near, far);
  if (c * (pose.maxWeights[2] + guard) >= blendCutoff) return true;
  // Each barycentric weight is affine. Maximize the upper bound at the vertices.
  // A surviving nearest frame also exceeds this cutoff at its original weight (>= 1/3).
  return (a + b + c) >= blendCutoff && pose.weights.some(([w0, w1, w2]) => a * w0 + b * w1 + c * w2 >= blendCutoff - 3 * guard * 255);
}

function convexHull(polygon: Polygon) {
  const sorted = polygon.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  function half(points: Polygon) {
    const chain: Polygon = [];
    for (const p of points) {
      while (chain.length >= 2 && cross(chain[chain.length - 2], chain[chain.length - 1], p) <= 0)
        chain.pop();
      chain.push(p);
    }
    chain.pop();
    return chain;
  }
  const lower = half(sorted);
  return lower.concat(half(sorted.reverse()));
}

// With one hull edge as base, a minimum enclosing triangle touches both sides at their midpoints.
// At that height h the hull width w maximizes h*w. Both sides are supporting lines through that slice.
function fitFar(hull: Polygon, bytes: Uint8Array) {
  if (!hull.length) return;
  let best = Infinity;
  const inset = farScale / Math.sqrt(2) + 1e-6;
  function candidate(a: Point, b: Point, c: Point) {
    const corners = [a, b, c];
    const area = cross(a, b, c);
    if (area <= 0 || area > best * 1.04) return;
    // Move each supporting line one rounding error out before quantizing the intersections.
    const perimeter = [
      Math.hypot(b[0] - c[0], b[1] - c[1]),
      Math.hypot(a[0] - c[0], a[1] - c[1]),
      Math.hypot(a[0] - b[0], a[1] - b[1]),
    ];
    const sum = perimeter[0] + perimeter[1] + perimeter[2];
    const ix = (a[0] * perimeter[0] + b[0] * perimeter[1] + c[0] * perimeter[2]) / sum;
    const iy = (a[1] * perimeter[0] + b[1] * perimeter[1] + c[1] * perimeter[2]) / sum;
    const factor = 1 + (inset * sum) / area;
    const q = corners.map(
      ([x, y]): Point => [
        byte((ix + (x - ix) * factor - TANGRAM_FAR_MIN) / farScale),
        byte((iy + (y - iy) * factor - TANGRAM_FAR_MIN) / farScale),
      ]
    );
    const decoded = q.map(
      ([x, y]): Point => [x * farScale + TANGRAM_FAR_MIN, y * farScale + TANGRAM_FAR_MIN]
    );
    const actual = cross(decoded[0], decoded[1], decoded[2]);
    if (actual <= 0 || actual >= best) return;
    for (let j = 0; j < 3; j++)
      for (const p of hull) if (cross(decoded[j], decoded[(j + 1) % 3], p) < 1e-9) return;
    best = actual;
    bytes.set(q.flat(), FAR_OFFSET * 4);
  }
  for (let i = 0; i < hull.length; i++) {
    const base = hull[i],
      end = hull[(i + 1) % hull.length];
    const dx = end[0] - base[0],
      dy = end[1] - base[1],
      len = Math.hypot(dx, dy),
      tx = dx / len,
      ty = dy / len;
    const xy = hull.map(
      ([x, y]): Point => [
        (x - base[0]) * tx + (y - base[1]) * ty,
        Math.max(0, -(x - base[0]) * ty + (y - base[1]) * tx),
      ]
    );
    let h = 0,
      left = 0,
      right = 0,
      maxProduct = 0,
      prevY = 0,
      prevL = 0,
      prevR = len;
    function consider(y: number, l: number, r: number) {
      if (y * (r - l) > maxProduct) {
        maxProduct = y * (r - l);
        h = y;
        left = l;
        right = r;
      }
    }
    let li = i,
      ri = (i + 1) % xy.length;
    // Both sides of a convex hull are monotone in height. Merge their vertex events once.
    for (let j = 0; j < xy.length; j++) {
      const nl = (li + xy.length - 1) % xy.length,
        nr = (ri + 1) % xy.length;
      const y = Math.min(xy[nl][1], xy[nr][1]);
      if (y <= prevY + 1e-9) break;
      const l = prevL + ((xy[nl][0] - prevL) * (y - prevY)) / (xy[nl][1] - prevY);
      const r = prevR + ((xy[nr][0] - prevR) * (y - prevY)) / (xy[nr][1] - prevY);
      const slope = (r - l - prevR + prevL) / (y - prevY);
      if (slope < 0) {
        const mid = (prevY - (prevR - prevL) / slope) / 2;
        if (mid > prevY && mid < y) {
          const t = (mid - prevY) / (y - prevY);
          consider(mid, prevL + (l - prevL) * t, prevR + (r - prevR) * t);
        }
      }
      consider(y, l, r);
      prevL = l;
      prevR = r;
      prevY = y;
      if (xy[nl][1] <= y + 1e-9) li = nl;
      if (xy[nr][1] <= y + 1e-9) ri = nr;
    }
    if (h <= 0 || 4 * maxProduct > best * 1.04) continue;
    const shrink = (right - left) / h;
    let lower = -Infinity,
      upper = Infinity;
    for (const [x, y] of xy) {
      const d = y - h;
      if (d > 1e-9) {
        upper = Math.min(upper, (x - left) / d);
        lower = Math.max(lower, (x - right) / d + shrink);
      }
      if (d < -1e-9) {
        lower = Math.max(lower, (x - left) / d);
        upper = Math.min(upper, (x - right) / d + shrink);
      }
    }
    if (lower > upper + 1e-7) continue;
    const world = (x: number, y: number): Point => [base[0] + tx * x - ty * y, base[1] + ty * x + tx * y];
    for (const s of [clamp(shrink / 2, lower, upper), lower, upper]) {
      candidate(world(left - s * h, 0), world(right - (s - shrink) * h, 0), world(left + s * h, 2 * h));
    }
  }
  // The byte range can exclude an unconstrained optimum. Also try tilted enclosing isosceles triangles.
  const steps = Number.isFinite(best) ? 2 : 32;
  for (let i = 0; i < steps; i++) {
    const angle = (i * tau) / steps,
      tx = Math.cos(angle),
      ty = Math.sin(angle);
    const xy = hull.map(([x, y]): Point => [x * tx + y * ty, -x * ty + y * tx]);
    const base = Math.min(...xy.map((p) => p[1]));
    for (const slope of [0.4, 0.6, 0.85, 1.15]) {
      let lo = Infinity,
        hi = -Infinity;
      for (const [x, y] of xy) {
        lo = Math.min(lo, x - slope * (y - base));
        hi = Math.max(hi, x + slope * (y - base));
      }
      const world = (x: number, y: number): Point => [tx * x - ty * y, ty * x + tx * y];
      candidate(world(lo, base), world(hi, base), world((lo + hi) / 2, base + (hi - lo) / (2 * slope)));
    }
  }
  if (Number.isFinite(best)) return;
  // Use the entire representable base width and move the base out to make
  // room for a quantized apex. Refuse a row that cannot be encoded intact.
  let fallbackArea = Infinity;
  for (const [c, s] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) {
    const local = hull.map(([x, y]): Point => [0.5 + (x - 0.5) * c + (y - 0.5) * s,
      0.5 - (x - 0.5) * s + (y - 0.5) * c]);
    const first = Math.floor((Math.min(...local.map(p => p[1])) - TANGRAM_FAR_MIN) / farScale);
    for (let base = first; base >= 0; base--) {
      const baseY = TANGRAM_FAR_MIN + base * farScale;
      let apexL = TANGRAM_FAR_MIN, apexR = TANGRAM_FAR_MAX;
      for (const [x, y] of local) {
        const t = (y - baseY) / (TANGRAM_FAR_MAX - baseY);
        if (t <= 0) continue;
        apexL = Math.max(apexL, (x + 1e-8 - (1 - t) * TANGRAM_FAR_MAX) / t);
        apexR = Math.min(apexR, (x - 1e-8 - (1 - t) * TANGRAM_FAR_MIN) / t);
      }
      const left = Math.ceil((apexL - TANGRAM_FAR_MIN) / farScale);
      const right = Math.floor((apexR - TANGRAM_FAR_MIN) / farScale);
      if (left > right) continue;
      const actual = (255 - base) * 255;
      if (actual < fallbackArea) {
        fallbackArea = actual;
        const triangle = [[0, base], [255, base], [Math.floor((left + right) / 2), 255]];
        bytes.set(triangle.flatMap(([x, y]) => [
          Math.round(127.5 + (x - 127.5) * c - (y - 127.5) * s),
          Math.round(127.5 + (x - 127.5) * s + (y - 127.5) * c),
        ]), FAR_OFFSET * 4);
      }
      break;
    }
  }
  if (!Number.isFinite(fallbackArea)) throw Error('Far cutout cannot contain the certified support within its byte range.');
}

function atlasCertificate(alpha: Uint8Array, depth: Uint8Array) {
  const certificate = new Uint8Array(CERT_SIZE ** 2 * 4);
  for (let by = 0, entry = 0; by < CERT_SIZE; by++) {
    for (let bx = 0; bx < CERT_SIZE; bx++, entry += 4) {
      const tx = Math.floor(bx / CERT_TILE_SIZE) * TILE_SIZE;
      const ty = Math.floor(by / CERT_TILE_SIZE) * TILE_SIZE;
      let mask = 0, lo = 255, hi = 0;
      for (let y = 0; y < ATLAS_CERT_BLOCK; y++) for (let x = 0; x < ATLAS_CERT_BLOCK; x++) {
        let opaque = false;
        const px = bx * ATLAS_CERT_BLOCK + x, py = by * ATLAS_CERT_BLOCK + y;
        for (let j = Math.max(ty, py - 1); j <= Math.min(ty + TILE_SIZE - 1, py + 1); j++) {
          for (let i = Math.max(tx, px - 1); i <= Math.min(tx + TILE_SIZE - 1, px + 1); i++) {
            const pixel = (j * ATLAS_SIZE + i) * 4 + 3;
            opaque ||= alpha[pixel] !== 0;
            lo = Math.min(lo, depth[pixel]);
            hi = Math.max(hi, depth[pixel]);
          }
        }
        if (opaque) mask |= 1 << (y * ATLAS_CERT_BLOCK + x);
      }
      certificate[entry] = mask & 255;
      certificate[entry + 1] = mask >> 8;
      certificate[entry + 2] = Math.max(0, lo - 1);
      certificate[entry + 3] = Math.min(255, hi + 1);
    }
  }
  return certificate;
}

function frameIntervals(certificate: Uint8Array, frame: number) {
  const integral = new Uint32Array((TILE_SIZE + 1) ** 2);
  const size = CERT_TILE_SIZE, stride = TILE_SIZE + 1;
  const lo = new Uint8Array(size ** 2), hi = new Uint8Array(size ** 2);
  const tx = (frame % ATLAS_GRID) * size, ty = Math.floor(frame / ATLAS_GRID) * size;
  const at = (x: number, y: number) => ((ty + y) * CERT_SIZE + tx + x) * 4;
  for (let y = 0; y < TILE_SIZE; y++) {
    let total = 0;
    for (let x = 0; x < TILE_SIZE; x++) {
      const entry = at(Math.floor(x / ATLAS_CERT_BLOCK), Math.floor(y / ATLAS_CERT_BLOCK));
      const bit = (y % ATLAS_CERT_BLOCK) * ATLAS_CERT_BLOCK + x % ATLAS_CERT_BLOCK;
      total += ((certificate[entry] | certificate[entry + 1] << 8) >> bit) & 1;
      integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + total;
    }
  }
  for (let y = 0, i = 0; y < size; y++) for (let x = 0; x < size; x++, i++) {
    const entry = at(x, y);
    lo[i] = certificate[entry + 2];
    hi[i] = certificate[entry + 3];
  }
  const levels = [{ size, lo, hi }];
  for (let prev = levels[0]; prev.size > 1;) {
    const n = prev.size / 2;
    const next = { size: n, lo: new Uint8Array(n ** 2), hi: new Uint8Array(n ** 2) };
    for (let y = 0, j = 0; y < n; y++) for (let x = 0; x < n; x++, j++) {
      const p = 2 * y * prev.size + 2 * x, q = p + prev.size;
      next.lo[j] = Math.min(prev.lo[p], prev.lo[p + 1], prev.lo[q], prev.lo[q + 1]);
      next.hi[j] = Math.max(prev.hi[p], prev.hi[p + 1], prev.hi[q], prev.hi[q + 1]);
    }
    levels.push(next);
    prev = next;
  }
  return { integral, levels };
}
type Frame = ReturnType<typeof frameIntervals>;

function atlasRange(frame: Frame, u: number, U: number, v: number, V: number, depth = false) {
  // The gutter clamp still allows taps into the first/last gutter texels.
  const tap = (value: number) => Math.floor(clamp(value * TILE_SIZE, TILE_GUTTER, TILE_SIZE - TILE_GUTTER) - 0.5);
  const x = tap(u - guard), X = tap(U + guard) + 1, y = tap(v - guard), Y = tap(V + guard) + 1;
  if (!depth) {
    const { integral } = frame, stride = TILE_SIZE + 1;
    return integral[(Y + 1) * stride + X + 1] + integral[y * stride + x]
      > integral[(Y + 1) * stride + x] + integral[y * stride + X + 1] ? 255 : 0;
  }
  const x0 = Math.floor(x / ATLAS_CERT_BLOCK), x1 = Math.floor(X / ATLAS_CERT_BLOCK);
  const y0 = Math.floor(y / ATLAS_CERT_BLOCK), y1 = Math.floor(Y / ATLAS_CERT_BLOCK);
  const mip = (x1 - x0 + 1) * (y1 - y0 + 1) <= 16
    ? 0 : 31 - Math.clz32(Math.min(x1 - x0 + 1, y1 - y0 + 1));
  const level = frame.levels[mip];
  let low = 255, high = 0;
  for (let y = y0 >> mip; y <= y1 >> mip; y++) for (let x = x0 >> mip; x <= x1 >> mip; x++) {
    const i = y * level.size + x;
    low = Math.min(low, level.lo[i]);
    high = Math.max(high, level.hi[i]);
  }
  return low * 256 + high;
}

type Span = { y0: number; y1: number; left: number; right: number };
function certifiedSupport(frames: Frame[], pose: Pose, pole: boolean): Span[] {
  const S = 256;
  const [lo, hi] = stripHeight(pole);
  const uv = (i: number) => lo + (hi - lo) * i / S;
  const square = (i: number) => 2 * uv(i) - 1;
  const left = new Int16Array(S).fill(S), right = new Int16Array(S).fill(-1);
  type Cell = { poses: Pose[]; children?: Cell[] };
  const root: Cell = { poses: pose.children };
  function collect(poses: Pose[], x: Range, y: Range, n: number, found: Pose[]) {
    for (const pose of poses) {
      const [a, b] = pose.eye;
      if (!possibleCoverage(frames, pose, x, y, a, b)) continue;
      if (pose.children.length && n <= 8) collect(pose.children, x, y, n, found);
      else if (n > 1 || possibleCoverage(frames, pose, x, y, a, (a + b) / 2)
        || possibleCoverage(frames, pose, x, y, (a + b) / 2, b)) found.push(pose);
    }
  }
  function visit(parent: Cell, index: number, x: number, y: number, n: number, fromLeft: boolean) {
    let needed = false;
    for (let j = y; j < y + n; j++) if (fromLeft ? x < left[j] : x + n > right[j]) { needed = true; break; }
    if (!needed) return;
    parent.children ??= [];
    let cell = parent.children[index];
    if (!cell) {
      const poses: Pose[] = [];
      collect(parent.poses, [square(x), square(x + n)], [square(y), square(y + n)], n, poses);
      cell = parent.children[index] = { poses };
    }
    if (!cell.poses.length) return;
    if (n === 1) {
      if (fromLeft) left[y] = Math.min(left[y], x);
      else right[y] = Math.max(right[y], x + n);
      return;
    }
    const h = n / 2, first = fromLeft ? x : x + h, second = fromLeft ? x + h : x;
    const a = fromLeft ? 0 : 2, b = 2 - a;
    visit(cell, a, first, y, h, fromLeft);
    visit(cell, a + 1, first, y + h, h, fromLeft);
    visit(cell, b, second, y, h, fromLeft);
    visit(cell, b + 1, second, y + h, h, fromLeft);
  }
  visit(root, 0, 0, 0, S, true);
  visit(root, 0, 0, 0, S, false);
  return Array.from(left).flatMap((x, i) => right[i] < 0 ? [] : [{
    y0: uv(i), y1: uv(i + 1), left: uv(x), right: uv(right[i]),
  }]);
}

function clippedPoints(spans: Span[], low = -Infinity, high = Infinity): Polygon {
  const points: Polygon = [];
  for (const { y0, y1, left, right } of spans) {
    const a = Math.max(y0, low), b = Math.min(y1, high);
    if (a >= b) continue;
    points.push([left, a], [right, a], [left, b], [right, b]);
  }
  return points;
}

const bandCode = (value: number) => (value - TANGRAM_BAND_MIN) / BAND_SCALE;
const bandUV = (code: number) => TANGRAM_BAND_MIN + code * BAND_SCALE;

function fitBand(spans: Span[], y0: number, y1: number) {
  const l: Point[] = [], r: Point[] = [];
  function extend(hull: Point[], y: number, x: number) {
    if (hull.at(-1)?.[0] === y) x = Math.max(x, hull.pop()![1]);
    const p: Point = [y, x];
    while (hull.length >= 2 && cross(hull.at(-2)!, hull.at(-1)!, p) >= 0) hull.pop();
    hull.push(p);
  }
  for (const span of spans) {
    const a = Math.max(y0, span.y0), b = Math.min(y1, span.y1);
    if (a >= b) continue;
    extend(l, a, -span.left); extend(l, b, -span.left);
    extend(r, a, span.right); extend(r, b, span.right);
  }
  if (!l.length) return { x: [0, 0, 0, 0], area: 0 };
  function edge(hull: Point[], sign: number) {
    let i = 1;
    const mid = (y0 + y1) / 2;
    while (i < hull.length - 1 && hull[i][0] < mid) i++;
    const [y, x] = hull[i - 1], [top, right] = hull[i];
    const slope = (right - x) / (top - y);
    const code = (v: number) => clamp(
      sign < 0 ? Math.floor(bandCode(v - guard)) : Math.ceil(bandCode(v + guard)), 0, 255);
    return [code(sign * (x + (y0 - y) * slope)), code(sign * (x + (y1 - y) * slope))];
  }
  let [l0, l1] = edge(l, -1), [r0, r1] = edge(r, 1);
  // Moving an out-of-range endpoint to the byte limit can invalidate the line.
  // Use that band's conservative rectangle when either side reaches the limit.
  if (l0 === 0 || l1 === 0 || r0 === 255 || r1 === 255) {
    l0 = l1 = clamp(Math.floor(bandCode(-Math.max(...l.map(p => p[1])) - guard)), 0, 255);
    r0 = r1 = clamp(Math.ceil(bandCode(Math.max(...r.map(p => p[1])) + guard)), 0, 255);
  }
  r0 = Math.max(l0, r0);
  r1 = Math.max(l1, r1);
  return { x: [l0, r0, l1, r1], area: (y1 - y0) * BAND_SCALE * (r0 - l0 + r1 - l1) / 2 };
}

function fitTangram(spans: Span[], bytes: Uint8Array, pole: boolean) {
  const first = clamp(Math.floor(bandCode(spans[0].y0 - guard)), 0, 255);
  const last = clamp(Math.ceil(bandCode(spans.at(-1)!.y1 + guard)), 0, 255);
  const edges = [first];
  if (!pole) for (let i = first + 2; i < last - 1; i += 2) edges.push(i);
  edges.push(last);
  const n = edges.length - 1;
  const fits = edges.map((a, i) => edges.map((b, j) => j > i ? fitBand(spans, bandUV(a), bandUV(b)) : undefined));
  let best = Infinity, codes: number[] = [];
  function consider(index: number[]) {
    const bands = index.slice(1).map((end, i) => fits[index[i]][end]!);
    const area = bands.reduce((a, band) => a + band.area, 0);
    if (area >= best) return;
    best = area;
    const y = index.map(i => edges[i]);
    while (y.length < 4) y.push(y.at(-1)!);
    codes = [...y, ...bands.flatMap(band => band.x)];
  }
  consider([0, n]);
  for (let a = 1; a < n; a++) {
    consider([0, a, n]);
    for (let b = a + 1; b < n; b++) consider([0, a, b, n]);
  }
  bytes.set(codes);
}

function fitStrips(spans: Span[], bytes: Uint8Array, pole: boolean) {
  const [lo, hi] = stripHeight(pole), step = (hi - lo) / STRIPS_ROWS;
  for (let i = 0; i < STRIPS_ROWS; i++) {
    const points = clippedPoints(spans, lo + i * step, lo + (i + 1) * step);
    bytes[STRIPS_OFFSET * 4 + 2 * i] = points.length
      ? clamp(Math.floor(bandCode(Math.min(...points.map(p => p[0])) - guard)), 0, 255) : 255;
    bytes[STRIPS_OFFSET * 4 + 2 * i + 1] = points.length
      ? clamp(Math.ceil(bandCode(Math.max(...points.map(p => p[0])) + guard)), 0, 255) : 0;
  }
}

function fitStar(spans: Span[], bytes: Uint8Array) {
  const offset = STAR_OFFSET * 4;
  const area = spans.reduce((sum, s) => sum + (s.right - s.left) * (s.y1 - s.y0), 0);
  const mean = (axis: (s: Span) => number) => spans.reduce(
    (sum, s) => sum + axis(s) * (s.right - s.left) * (s.y1 - s.y0), 0) / area;
  const cx = (bytes[offset + 16] = byte(clamp(mean(s => (s.left + s.right) / 2), 0.25, 0.75) * 255)) / 255;
  const cy = (bytes[offset + 17] = byte(clamp(mean(s => (s.y0 + s.y1) / 2), 0.25, 0.75) * 255)) / 255;
  for (let i = 0; i < STAR_RAYS; i++) {
    const n = (i + 1) % STAR_RAYS;
    const a = STAR_AXES[i], b = STAR_AXES[n];
    const mid: Point = [a[0] - a[1] * Math.tan(Math.PI / STAR_RAYS), a[1] + a[0] * Math.tan(Math.PI / STAR_RAYS)];
    let radius = 0;
    for (const { y0, y1, left, right } of spans) {
      const box = [[left - cx, y0 - cy], [right - cx, y0 - cy], [right - cx, y1 - cy], [left - cx, y1 - cy]] as Polygon;
      for (const p of sectorPoints(box, a, b)) radius = Math.max(radius, p[0] * mid[0] + p[1] * mid[1]);
    }
    const value = Math.ceil((radius + guard) * 255 / STAR_RADIUS_UV);
    if (value > 255) throw Error('Star radius exceeds its encoding.');
    bytes[offset + i] = Math.max(value, bytes[offset + i]);
    bytes[offset + n] = Math.max(value, bytes[offset + n]);
  }
}

function sectorPoints(box: Polygon, a: Point, b: Point) {
  const origin: Point = [0, 0];
  function clip(poly: Polygon, side: (p: Point) => number) {
    const result: Polygon = [];
    for (let i = 0; i < poly.length; i++) {
      const p = poly[i], q = poly[(i + 1) % poly.length], x = side(p), y = side(q);
      if (x >= 0) result.push(p);
      if ((x >= 0) !== (y >= 0)) {
        const t = x / (x - y);
        result.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
      }
    }
    return result;
  }
  return clip(clip(box, p => cross(origin, a, p)), p => cross(origin, p, b));
}

function verify(spans: Span[], shapes: ReturnType<typeof decodeShapes>, row: number) {
  const inside = (poly: Polygon, p: Point, skip = -1) =>
    poly.every((a, i) => i === skip || cross(a, poly[(i + 1) % poly.length], p) >= -1e-12);
  for (const method of ['tangram', 'strips'] as const) {
    const shapesByY = shapes[method];
    for (const { y0, y1, left, right } of spans) {
      const cuts = [y0, y1, ...shapesByY.flatMap(p => [p[0][1], p[2][1]])
        .filter(y => y > y0 && y < y1)].sort((a, b) => a - b);
      for (let i = 1; i < cuts.length; i++) {
        const corners: Polygon = [[left, cuts[i - 1]], [right, cuts[i - 1]], [right, cuts[i]], [left, cuts[i]]];
        if (!shapesByY.some(p => corners.every(c => inside(p, c)))) throw Error(`${method} failed containment at row ${row}: ${JSON.stringify({ corners, shapesByY })}`);
      }
    }
  }
  for (const point of clippedPoints(spans)) {
    if (!inside(shapes.far1[0], point)) throw Error(`Far containment failed at row ${row}`);
  }
  const center = shapes.star[0][0];
  for (const { y0, y1, left, right } of spans) for (let i = 0; i < STAR_RAYS; i++) {
    const box = [[left - center[0], y0 - center[1]], [right - center[0], y0 - center[1]],
      [right - center[0], y1 - center[1]], [left - center[0], y1 - center[1]]] as Polygon;
    const sector = sectorPoints(box, STAR_AXES[i], STAR_AXES[(i + 1) % STAR_RAYS]);
    if (sector.some(([x, y]) => !inside(shapes.star[i], [x + center[0], y + center[1]]))) {
      throw Error(`Star containment failed at row ${row}`);
    }
  }
}

export function bakeSpecies(species: SpeciesId) {
  const { albedoBytes, normalDepthBytes } = cpuBakeAtlases(species);
  const certificate = atlasCertificate(albedoBytes, normalDepthBytes);
  for (const [offset, low, high] of referenceDepth[species]) {
    certificate[offset + 2] = Math.min(certificate[offset + 2], low);
    certificate[offset + 3] = Math.max(certificate[offset + 3], high);
  }
  const frames = frameBases.map((_, i) => frameIntervals(certificate, i));
  const bytes = new Uint8Array(CUTOUT_ROW_COUNT * CUTOUT_LUT_WIDTH * 4);
  const areas = [];
  const horizon = { far: { rows: 0, tangram: 0, far1: 0, strips: 0, star: 0 }, near: { rows: 0, tangram: 0, far1: 0, strips: 0, star: 0 } };
  for (let row = 0; row < CUTOUT_ROW_COUNT; row++) {
    const { frameIndices, triIndex } = cutoutRowView(row);
    const pole = isOverheadPoleTri(triIndex);
    const bases = frameIndices.map(i => frameBases[i]);
    const pose = row < CUTOUT_UPPER_ROWS ? viewDomain(row, bases) : horizonDomain(row, bases);
    const spans = certifiedSupport(frameIndices.map(i => frames[i]), pose, pole);
    if (!spans.length) throw Error(`Empty cutout support at row ${row}`);
    const start = row * CUTOUT_LUT_WIDTH * 4;
    const target = bytes.subarray(start, start + CUTOUT_LUT_WIDTH * 4);
    fitTangram(spans, target, pole);
    fitFar(convexHull(clippedPoints(spans)), target);
    fitStrips(spans, target, pole);
    fitStar(spans, target);
    const shapes = decodeShapes(target, pole);
    verify(spans, shapes, row);
    if (row >= CUTOUT_UPPER_ROWS) {
      const tier = horizon[horizonRowSegment(row).near ? 'near' : 'far'];
      tier.rows++;
      for (const method of ['tangram', 'far1', 'strips', 'star'] as const) {
        tier[method] += 100 * shapes[method].reduce((sum, p) => sum + polygonArea(p), 0);
      }
    }
    if (row < CUTOUT_TRI_COUNT) areas.push({
      row, triIndex, quads: shapes.tangram.length, area: 100 * shapes.tangram.reduce((sum, p) => sum + polygonArea(p), 0),
    });
  }
  for (const tier of Object.values(horizon)) {
    for (const method of ['tangram', 'far1', 'strips', 'star'] as const) tier[method] /= tier.rows;
  }
  return { bytes, certificate, coverage: denseHoldout(bytes, albedoBytes, normalDepthBytes), stats: {
    mean: areas.reduce((sum, a) => sum + a.area, 0) / CUTOUT_TRI_COUNT,
    side: areas.filter(a => a.triIndex === 82),
    pole: areas.filter(a => a.triIndex === 48 || a.triIndex === 49),
    horizon,
  } };
}
