import * as THREE from 'three';
import { bleedAtlasEdges, cutoutRowView, hemiOctaBasis, horizonRowSegment, isHemiBasisRow, octUVToDir, uprightCardBasis } from '../src/core/octahedral';
import { BAND_SCALE, CERT_SIZE, CERT_TILE_SIZE, decodeShapes, decodeTangramPolygons, decodeTangramTriangles, FAR_OFFSET, FAR_SCALE, polygonArea, STAR_AXES, STAR_OFFSET, stripHeight, STRIPS_OFFSET } from '../src/core/cutout-layout';
import {
  A2C_ALPHA_MIN, ALPHA_CUTOFF, ATLAS_CELLS, ATLAS_CERT_BLOCK, ATLAS_GRID, ATLAS_SIZE, CUTOUT_CELLS, CUTOUT_FAR, CUTOUT_NEAR, CUTOUT_LUT_WIDTH,
  CUTOUT_MIN_SIN, CUTOUT_ROW_COUNT, CUTOUT_SEAM_PAD, CUTOUT_TRI_COUNT, CUTOUT_UPPER_ROWS, CUTOUT_VIEW_EPSILON, MAX_PARALLAX_SHIFT,
  STAR_RADIUS_UV, STAR_RAYS, STRIPS_ROWS, TANGRAM_BAND_MIN,
  TANGRAM_FAR_MAX, TANGRAM_FAR_MIN, TILE_GUTTER, TILE_SIZE, type CutoutPoint as Point, type CutoutPolygon as Polygon, type SpeciesId, type TangramQualitySummary,
} from '../src/core/types';
import { fitTangram as fitAdaptive, orientation, verifyExactBoxUnionCoverage, type ClosedBox, type FitWitness } from './adaptive-fit';
import { isHemiBasisTangramRow, selectTangramRow, tangramHorizonRowSegment, tangramRowView, selectViewTriangle } from '../src/core/octahedral';
import { decodeGuardedTriangle, decodeLegacyShapes, triangleMinAngleDeg, validateTangramRowBytes, validateAtlasCertificate, FINE_ALPHA_CAPS } from '../src/core/cutout-layout';
import { LEGACY_CUTOUT_CELLS, TANGRAM_TOTAL_ROWS, TANGRAM_UPPER_ROWS, TANGRAM_UPPER_ROWS_PER_TIER } from '../src/core/types';
import { selectFineBlocks } from './cutout-reference-depth';
import { createProceduralTree } from '../src/core/trees';
import { referenceDepth } from './cutout-reference-depth';
import { denseHoldout, direction } from './cutout-holdout';

type Range = [number, number];
type Weights = [number, number, number];
type Basis = ReturnType<typeof uprightCardBasis>;
const guard = 0.00002;
const blendCutoff = A2C_ALPHA_MIN * 255 - 0.5;
const nearestCutoff = ALPHA_CUTOFF * 255 - 0.5;
const radiusInCard = (1 - 2 * TILE_GUTTER / TILE_SIZE) / 1.03;
const GUARD_48 = (0.405 / 48) * (1 + (1 / (7.35 * radiusInCard)) ** 2);
const GUARD_24 = GUARD_48 * 2;
const GUARD_128 = GUARD_48 * (48 / 128);
// The shader does not clamp its guard. Even the 400px forest viewport at 4x MSAA,
// 40° FOV, 1250 far plane, minimum 1.70 world half-extent and maximum 1.22 tilt
// stays below 0.34 (including the cull sphere and the farthest card corner).
const MAX_TESTED_GUARD = 0.375;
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
  // Row workers only read the finished atlas. Share its buffers across the bake.
  const albedoBytes = new Uint8Array(new SharedArrayBuffer(ATLAS_SIZE * ATLAS_SIZE * 4));
  const normalDepthBytes = new Uint8Array(new SharedArrayBuffer(ATLAS_SIZE * ATLAS_SIZE * 4));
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
type Pose = { weights: Weights[]; order: number[]; witness: number[]; frames: Projection[]; clips?: [Axis, Axis]; eye: Range; children: Pose[] };
const unitX = new THREE.Vector3(1, 0, 0), unitY = new THREE.Vector3(0, 1, 0), unitZ = new THREE.Vector3(0, 0, 1);

function dominantFrames(weights: Weights[]) {
  // Clip in barycentric space. A frame's dominance region can lie between vertices.
  return [0, 1, 2].map(i => {
    let polygon = weights;
    for (let j = 0; j < 3; j++) {
      if (j === i) continue;
      const next: Weights[] = [];
      for (let k = 0; k < polygon.length; k++) {
        const a = polygon[k], b = polygon[(k + 1) % polygon.length];
        const da = a[i] - a[j] + 2 * guard, db = b[i] - b[j] + 2 * guard;
        if (da >= 0) next.push(a);
        if ((da >= 0) !== (db >= 0)) {
          const t = da / (da - db);
          next.push(a.map((x, n) => x + t * (b[n] - x)) as Weights);
        }
      }
      polygon = next;
    }
    return polygon.length > 0;
  });
}

function weightRegion(weights: Weights[]) {
  const dominant = dominantFrames(weights);
  const maxima = [0,1,2].map(i => Math.max(...weights.map(w => w[i])));
  const order = [0,1,2].filter(i => maxima[i] > 0 || dominant[i]).sort((a,b) => maxima[b]-maxima[a]);
  // Either mode of this one frame can already certify a possible hit.
  const witness = maxima.map((w,i) => Math.min(blendCutoff/w, dominant[i] ? nearestCutoff : Infinity));
  return {weights, order, witness};
}

type AngularDomain = { upper?: Weights[]; t0?: number; t1?: number; sin?: Range };
function viewDomain(row: number, frames: Basis[], domain?: AngularDomain, limits?: Range): Pose {
  const view = domain ? tangramRowView(row) : cutoutRowView(row);
  const isPole = domain ? isHemiBasisTangramRow(row) : isHemiBasisRow(row);
  const cells = domain ? CUTOUT_CELLS : LEGACY_CUTOUT_CELLS;
  const near = row >= (domain ? TANGRAM_UPPER_ROWS_PER_TIER : CUTOUT_TRI_COUNT);
  const corners = view.vertices.map(([u, v]) => new THREE.Vector3(u - v, 0, u + v - cells));
  // Octahedral coordinates are affine on each side of the x/z folds. Their
  // intersections bound every normalized view vector in the subtriangle.
  const [a, b, c] = view.frameCoords;
  const det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
  const weightAt = ([u, v]: number[]) => {
    const x = u * ATLAS_CELLS / cells - a[0], y = v * ATLAS_CELLS / cells - a[1];
    const wb = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / det;
    const wc = ((b[0] - a[0]) * y - (b[1] - a[1]) * x) / det;
    return [1 - wb - wc, wb, wc] as Weights;
  };
  const rounding = 2 * CUTOUT_VIEW_EPSILON;
  const [minR, maxR] = limits ?? (near ? [CUTOUT_NEAR, CUTOUT_FAR] : [CUTOUT_FAR, Infinity]);
  const eye: Range = [1 / ((maxR + rounding) * radiusInCard), 1 / ((minR - rounding) * radiusInCard)];
  function make(vertices: Weights[], level: number): Pose {
    const points = vertices.map(weights => {
      const p = corners.reduce((sum, corner, i) => sum.addScaledVector(corner, weights[i]), new THREE.Vector3());
      p.y = Math.max(0, cells - Math.abs(p.x) - Math.abs(p.z));
      return p;
    });
    const eyePoints = [...points];
    for (let i = 0; i < points.length; i++) {
      const a = points[i], b = points[(i + 1) % points.length];
      for (const key of ["x", "z"] as const) {
        if (a[key] * b[key] >= 0) continue;
        const p = a.clone().lerp(b, a[key] / (a[key] - b[key]));
        p.y = Math.max(0, cells - Math.abs(p.x) - Math.abs(p.z));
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
        keys: keys.length ? keys.map(p => {
          const rr = p.right.dot(basis.right), ru = p.right.dot(basis.up);
          const ur = p.up.dot(basis.right), uu = p.up.dot(basis.up);
          return [p.forward.dot(basis.forward), p.right.dot(basis.forward), p.up.dot(basis.forward),
            uu, -ru, -ur, rr, p.forward.dot(basis.right), p.forward.dot(basis.up),
            rr, ur, ru, uu, (Math.abs(uu) + Math.abs(ru)) / 2, (Math.abs(ur) + Math.abs(rr)) / 2];
        }) : undefined };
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
      ...weightRegion(weights),
      frames: frames.map(projection), eye, clips, children: [],
    };
    if (level > 0) {
      const mid = (a: Weights, b: Weights): Weights => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
      const [a, b, c] = vertices, ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      pose.children = [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]].map(v => make(v, level - 1));
    }
    return pose;
  }
  const rootWeights = view.vertices.map(weightAt);
  return make(domain?.upper ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]], domain ? 0 : 4);
}

function horizonDomain(row: number, frames: Basis[], domain?: AngularDomain): Pose {
  const { start, end, near } = domain ? tangramHorizonRowSegment(row) : horizonRowSegment(row);
  const { frameCoords } = domain ? tangramRowView(row) : cutoutRowView(row);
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
      ...weightRegion(weights),
      frames: frames.map(projection), eye, children: [],
    };
    if (level > 0) {
      const t = (t0 + t1) / 2, s = (sin[0] + sin[1]) / 2;
      pose.children = ([[sin[0], s], [s, sin[1]]] as Range[]).flatMap(el =>
        [make(t0, t, el, level - 1), make(t, t1, el, level - 1)]);
    }
    return pose;
  }
  return make(domain?.t0 ?? 0, domain?.t1 ?? 1, domain?.sin ?? [CUTOUT_MIN_SIN - rounding, 0], domain ? 0 : 4);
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

const emptyAlpha: Range = [0, 0], fullAlpha: Range = [255, 255];
function frameAlpha(frame: Frame, p: Projection, x: number, X: number, y: number, Y: number, near: number, far: number, witness: number): Range {
  const zr = p.f.r, zu = p.f.u;
  const z = affineLow(zr, zu, x, X, y, Y), Z = affineHigh(zr, zu, x, X, y, Y);
  const a = p.f.e[0] - Z * (Z > 0 ? far : near);
  const b = p.f.e[1] - z * (z < 0 ? far : near);
  // A perspective ray is scaled by inverse distance. A shadow ray has unit length.
  const floor = near === 0 && !p.perspective ? 0.15 : 0.15 * far;
  const l = Math.max(a, 0.15 * near), L = Math.max(b, floor);
  if (l <= 0) return fullAlpha;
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
      // Support cells are squares, so the two half-width terms share one coefficient.
      const padU = dn + p.error * h + h * key[13], padV = dn + p.error * h + h * key[14];
      const nearDen = key[0] - z * near, farDen = key[0] - z * far;
      const nearLow = nearDen - dl, farLow = farDen - dl;
      if (Math.min(nearLow, farLow) <= 0) {
        u0 = v0 = r0 = t0 = -Infinity;
        u1 = v1 = r1 = t1 = Infinity;
        break;
      }
      const nearMax = 1 / nearLow, farMax = 1 / farLow;
      const nearMin = 1 / (nearDen + dl), farMin = 1 / (farDen + dl);
      // UV numerators are independent of distance. Shift numerators need their matching endpoint.
      const invMin = Math.min(nearMin, farMin), invMax = Math.max(nearMax, farMax);
      u0 = Math.min(u0, (du - padU) * (du < padU ? invMax : invMin));
      u1 = Math.max(u1, (du + padU) * (du > -padU ? invMax : invMin));
      v0 = Math.min(v0, (dv - padV) * (dv < padV ? invMax : invMin));
      v1 = Math.max(v1, (dv + padV) * (dv > -padV ? invMax : invMin));
      const rn = key[7] - near * rx, rf = key[7] - far * rx;
      const tn = key[8] - near * ry, tf = key[8] - far * ry;
      r0 = Math.min(r0, (rn - dl) * (rn < dl ? nearMax : nearMin), (rf - dl) * (rf < dl ? farMax : farMin));
      r1 = Math.max(r1, (rn + dl) * (rn > -dl ? nearMax : nearMin), (rf + dl) * (rf > -dl ? farMax : farMin));
      t0 = Math.min(t0, (tn - dl) * (tn < dl ? nearMax : nearMin), (tf - dl) * (tf < dl ? farMax : farMin));
      t1 = Math.max(t1, (tn + dl) * (tn > -dl ? nearMax : nearMin), (tf + dl) * (tf > -dl ? farMax : farMin));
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
  let plain = 0;
  if (!floored) {
    if (outsideTile(u, U, v, V)) return emptyAlpha;
    plain = maxAlpha(frame, u, U, v, V);
    if (plain >= witness) return [plain,255]; // The caller accepts the plain channel immediately.
  }
  const px = affineLow(p.r.r, p.r.u, x, X, y, Y), PX = affineHigh(p.r.r, p.r.u, x, X, y, Y);
  const py = affineLow(p.u.r, p.u.u, x, X, y, Y), PY = affineHigh(p.u.r, p.u.u, x, X, y, Y);
  const sx0 = p.r.e[0] - PX * (PX > 0 ? far : near), sx1 = p.r.e[1] - px * (px < 0 ? far : near);
  const sy0 = p.u.e[0] - PY * (PY > 0 ? far : near), sy1 = p.u.e[1] - py * (py < 0 ? far : near);
  const sx = Math.max(sxMin, sx0 * (sx0 < 0 ? invl : invL)), SX = Math.min(sxMax, sx1 * (sx1 > 0 ? invl : invL));
  const sy = Math.max(syMin, sy0 * (sy0 < 0 ? invl : invL)), SY = Math.min(syMax, sy1 * (sy1 > 0 ? invl : invL));
  if (floored) {
    u = 0.5 + 0.5 * px - productHigh(sx, SX, z, Z);
    U = 0.5 + 0.5 * PX - productLow(sx, SX, z, Z);
    v = 0.5 + 0.5 * py - productHigh(sy, SY, z, Z);
    V = 0.5 + 0.5 * PY - productLow(sy, SY, z, Z);
    if (outsideTile(u, U, v, V)) return emptyAlpha;
    plain = maxAlpha(frame, u, U, v, V);
    if (plain >= witness) return [plain,255];
  }

  const shift = MAX_PARALLAX_SHIFT;
  const depth = depthRange(frame, u, U, v, V);
  const d = 2 * (depth >> 8) / 255 - 1 - guard, D = 2 * (depth & 255) / 255 - 1 + guard;
  const cu = Math.max(u + clamp(productLow(sx, SX, d, D), -shift, shift),
    clamp(0.5 + 0.5 * px + productLow(sx, SX, d - Z, D - z), u - shift, u + shift));
  const CU = Math.min(U + clamp(productHigh(sx, SX, d, D), -shift, shift),
    clamp(0.5 + 0.5 * PX + productHigh(sx, SX, d - Z, D - z), U - shift, U + shift));
  const cv = Math.max(v + clamp(productLow(sy, SY, d, D), -shift, shift),
    clamp(0.5 + 0.5 * py + productLow(sy, SY, d - Z, D - z), v - shift, v + shift));
  const CV = Math.min(V + clamp(productHigh(sy, SY, d, D), -shift, shift),
    clamp(0.5 + 0.5 * PY + productHigh(sy, SY, d - Z, D - z), V - shift, V + shift));
  return [plain, outsideTile(cu, CU, cv, CV) ? 0 : maxAlpha(frame, cu, CU, cv, CV)];
}

function outsideTile(u: number, U: number, v: number, V: number) {
  return U < -guard || u > 1 + guard || V < -guard || v > 1 + guard;
}

function possibleCoverage(frames: Frame[], pose: Pose, x: Range, y: Range, near: number, far: number) {
  const xl = x[0], xh = x[1], yl = y[0], yh = y[1];
  if (pose.clips?.some(a => affineHigh(a.r, a.u, xl, xh, yl, yh) < -1 - guard
    || affineLow(a.r, a.u, xl, xh, yl, yh) > 1 + guard)) return false;
  let p0 = 0, p1 = 0, p2 = 0, s0 = 0, s1 = 0, s2 = 0;
  for (const i of pose.order) {
    const bounds = frameAlpha(frames[i],pose.frames[i],xl,xh,yl,yh,near,far,pose.witness[i]);
    const plain = bounds[0], shifted = bounds[1];
    if (plain >= pose.witness[i] || shifted >= pose.witness[i]) return true;
    if (i === 0) { p0 = plain; s0 = shifted; }
    else if (i === 1) { p1 = plain; s1 = shifted; }
    else { p2 = plain; s2 = shifted; }
  }
  if (p0 + p1 + p2 < blendCutoff && s0 + s1 + s2 < blendCutoff) return false;
  // Each mode uses a single set of affine weights over the whole pose.
  for (const w of pose.weights) {
    if (w[0]*p0 + w[1]*p1 + w[2]*p2 >= blendCutoff || w[0]*s0 + w[1]*s1 + w[2]*s2 >= blendCutoff) return true;
  }
  return false;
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

const DEPTH_CACHE_BITS = 12;

function frameIntervals(certificate: Uint8Array, frame: number) {
  const alpha = new Uint8Array(TILE_SIZE ** 2);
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
      const covered = ((certificate[entry] | certificate[entry + 1] << 8) >> bit) & 1;
      alpha[y * TILE_SIZE + x] = covered * 255;
      total += covered;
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
  return { alpha, integral, levels, depthKeys: new Int32Array(1 << DEPTH_CACHE_BITS).fill(-1),
    depthValues: new Uint16Array(1 << DEPTH_CACHE_BITS) };
}
type Frame = ReturnType<typeof frameIntervals>;

const texel = (value: number) => clamp(value * TILE_SIZE, TILE_GUTTER, TILE_SIZE - TILE_GUTTER) - 0.5;

function maxAlpha(frame: Frame, u: number, U: number, v: number, V: number) {
  const x = texel(u - guard), X = texel(U + guard), y = texel(v - guard), Y = texel(V + guard);
  const l = Math.floor(x), r = Math.ceil(X), b = Math.floor(y), t = Math.ceil(Y);
  const { integral, alpha } = frame, stride = TILE_SIZE + 1;
  const any = (x0: number, x1: number, y0: number, y1: number) => x0 <= x1 && y0 <= y1 &&
    integral[(y1 + 1) * stride + x1 + 1] + integral[y0 * stride + x0] >
    integral[(y1 + 1) * stride + x0] + integral[y0 * stride + x1 + 1];
  if (!any(l, r, b, t)) return 0;
  const firstX = Math.ceil(x), lastX = Math.floor(X), firstY = Math.ceil(y), lastY = Math.floor(Y);
  if (any(firstX, lastX, firstY, lastY)) return 255;
  // A bilinear patch attains its maximum at a corner. Interior grid vertices are
  // zero here; the remaining vertices are the four corners and grid crossings on the rim.
  function sample(px: number, py: number) {
    const ix = Math.floor(px), iy = Math.floor(py), a = px - ix, b = py - iy;
    const p = iy * TILE_SIZE + ix, q = p + TILE_SIZE;
    return (1-b) * ((1-a)*alpha[p] + a*alpha[p+1]) + b * ((1-a)*alpha[q] + a*alpha[q+1]);
  }
  let max = Math.max(sample(x,y), sample(X,y), sample(x,Y), sample(X,Y));
  if (firstY <= lastY) {
    if (any(firstX,lastX,b,b)) max = Math.max(max,255*(firstY-y));
    if (any(firstX,lastX,t,t)) max = Math.max(max,255*(Y-lastY));
  } else for (let i = firstX; i <= lastX; i++) max = Math.max(max, sample(i,y), sample(i,Y));
  if (firstX <= lastX) {
    if (any(l,l,firstY,lastY)) max = Math.max(max,255*(firstX-x));
    if (any(r,r,firstY,lastY)) max = Math.max(max,255*(X-lastX));
  } else for (let j = firstY; j <= lastY; j++) max = Math.max(max, sample(x,j), sample(X,j));
  return max;
}

function depthRange(frame: Frame, u: number, U: number, v: number, V: number) {
  // The gutter clamp still allows taps into the first/last gutter texels.
  const tap = (value: number) => Math.floor(texel(value));
  const x = tap(u - guard), X = tap(U + guard) + 1, y = tap(v - guard), Y = tap(V + guard) + 1;
  const x0 = Math.floor(x / ATLAS_CERT_BLOCK), x1 = Math.floor(X / ATLAS_CERT_BLOCK);
  const y0 = Math.floor(y / ATLAS_CERT_BLOCK), y1 = Math.floor(Y / ATLAS_CERT_BLOCK);
  // Nearby rays repeat the same certificate-block rectangle. A collision only evicts a result.
  const key = ((y0 * CERT_TILE_SIZE + x0) * CERT_TILE_SIZE + y1) * CERT_TILE_SIZE + x1;
  const slot = Math.imul(key ^ (key >>> DEPTH_CACHE_BITS), 0x9e3779b1) >>> (32 - DEPTH_CACHE_BITS);
  if (frame.depthKeys[slot] === key) return frame.depthValues[slot];
  const mip = (x1 - x0 + 1) * (y1 - y0 + 1) <= 16
    ? 0 : 31 - Math.clz32(Math.min(x1 - x0 + 1, y1 - y0 + 1));
  const level = frame.levels[mip];
  let low = 255, high = 0;
  for (let y = y0 >> mip; y <= y1 >> mip; y++) for (let x = x0 >> mip; x <= x1 >> mip; x++) {
    const i = y * level.size + x;
    low = Math.min(low, level.lo[i]);
    high = Math.max(high, level.hi[i]);
  }
  const result = low * 256 + high;
  frame.depthValues[slot] = result;
  frame.depthKeys[slot] = key;
  return result;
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
  function leaf(poses: Pose[], x: Range, y: Range): boolean {
    for (const pose of poses) {
      const [a,b] = pose.eye;
      if (pose.children.length) {
        if (possibleCoverage(frames,pose,x,y,a,b) && leaf(pose.children,x,y)) return true;
      } else if (possibleCoverage(frames,pose,x,y,a,(a+b)/2) || possibleCoverage(frames,pose,x,y,(a+b)/2,b)) return true;
    }
    return false;
  }
  function collect(poses: Pose[], x: Range, y: Range, n: number, found: Pose[]) {
    for (const pose of poses) {
      const [a, b] = pose.eye;
      if (!possibleCoverage(frames, pose, x, y, a, b)) continue;
      if (pose.children.length && n === 8) {
        for (const child of pose.children) {
          if (possibleCoverage(frames,child,x,y,a,b)) found.push(child);
        }
      } else found.push(pose);
    }
  }
  function visit(parent: Cell, index: number, x: number, y: number, n: number, fromLeft: boolean) {
    let needed = false;
    for (let j = y; j < y + n; j++) if (fromLeft ? x < left[j] : x + n > right[j]) { needed = true; break; }
    if (!needed) return;
    if (n === 1) {
      if (leaf(parent.poses,[square(x),square(x+1)],[square(y),square(y+1)])) {
        if (fromLeft) left[y] = Math.min(left[y], x);
        else right[y] = Math.max(right[y], x+1);
      }
      return;
    }
    parent.children ??= [];
    let cell = parent.children[index];
    if (!cell) {
      const poses: Pose[] = [];
      collect(parent.poses, [square(x), square(x + n)], [square(y), square(y + n)], n, poses);
      cell = parent.children[index] = { poses };
    }
    if (!cell.poses.length) return;
    const h = n / 2, first = fromLeft ? x : x + h, second = fromLeft ? x + h : x;
    const a = fromLeft ? 0 : 2, b = 2 - a;
    visit(cell, a, first, y, h, fromLeft);
    visit(cell, a + 1, first, y + h, h, fromLeft);
    visit(cell, b, second, y, h, fromLeft);
    visit(cell, b + 1, second, y + h, h, fromLeft);
  }
  visit(root, 0, 0, 0, S, true);
  visit(root, 0, 0, 0, S, false);
  const spans: Span[] = [];
  for (let start = 0, end = 0; start < S; start = end) {
    end = start + 1;
    while (end < S && left[end] === left[start] && right[end] === right[start]) end++;
    if (right[start] >= 0) spans.push({ y0: uv(start), y1: uv(end), left: uv(left[start]), right: uv(right[start]) });
  }
  return spans;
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

type Triangle = [Point, Point, Point];
function triangleMetrics([a, b, c]: Triangle) {
  const twiceArea = cross(a, b, c);
  const ab = (a[0]-b[0])**2 + (a[1]-b[1])**2, bc = (b[0]-c[0])**2 + (b[1]-c[1])**2;
  const ca = (c[0]-a[0])**2 + (c[1]-a[1])**2;
  // The smallest angle lies between the two longest sides.
  const sin = twiceArea / Math.sqrt(Math.max(ab*bc, bc*ca, ca*ab));
  return { twiceArea, sin, aspect: Math.max(ab, bc, ca) / twiceArea };
}

const sin18 = Math.sin(Math.PI / 10), sin15 = Math.sin(Math.PI / 12);
function validTriangle(m: ReturnType<typeof triangleMetrics>, g: number) {
  return m.twiceArea > 1e-10 && m.sin >= (g === 0 || g === GUARD_48 ? sin18 : sin15) && m.aspect <= 8;
}

function proxy(tris: Triangle[], height: number) {
  let score = 0;
  for (const [a,b,c] of tris) {
    // Each axis travels from its minimum to maximum and back around the triangle.
    const width = Math.max(a[0], b[0], c[0]) - Math.min(a[0], b[0], c[0]);
    const depth = Math.max(a[1], b[1], c[1]) - Math.min(a[1], b[1], c[1]);
    score += cross(a,b,c) / 2 + (width + depth) / height + 1 / (height * height);
  }
  return score;
}

type BandFit = { y0: number; y1: number; x: number[]; score: number; rasterCost: number };
function fitBand(spans: Span[], y0: number, y1: number, allowTopApex: boolean, allowBotApex: boolean,
  crown?: BandFit): BandFit | undefined {
  // Hull coordinates are (byte-height, outward byte-distance); each chain is concave.
  const left: Point[] = [], right: Point[] = [], widths: Point[] = [];
  let minX = Infinity, maxX = -Infinity;
  function extend(hull: Point[], y: number, x: number) {
    if (hull.length && hull[hull.length-1][0] === y) x = Math.max(x, hull.pop()![1]);
    const p: Point = [y,x];
    while (hull.length >= 2 && cross(hull[hull.length-2], hull[hull.length-1], p) >= 0) hull.pop();
    hull.push(p);
  }
  let start = 0, end = spans.length;
  while (start < end) {
    const mid = (start + end) >>> 1;
    if (spans[mid].y1 <= y0) start = mid + 1;
    else end = mid;
  }
  for (let i = start; i < spans.length && spans[i].y0 < y1; i++) {
    const span = spans[i];
    const a = Math.max(y0, span.y0), b = Math.min(y1, span.y1);
    if (a >= b) continue;
    extend(left,a,-span.left); extend(left,b,-span.left);
    extend(right,a,span.right); extend(right,b,span.right);
    if (allowTopApex || allowBotApex) {
      extend(widths,a,span.right-span.left); extend(widths,b,span.right-span.left);
    }
    minX = Math.min(minX, span.left); maxX = Math.max(maxX, span.right);
  }
  if (!left.length) return;
  let best = crown;
  const encoded = new Uint8Array(16);
  function tryBand(a: number, b: number, l0: number, r0: number, l1: number, r1: number) {
    const h = b-a, w0 = r0-l0, w1 = r1-l1;
    if (a < 0 || b > 255 || h <= 0 || l0 < 0 || l1 < 0 || r0 > 255 || r1 > 255 ||
        w0 < 0 || w1 < 0 || w0+w1 <= 0 || Math.max(Math.abs(l1-l0), Math.abs(r1-r0)) > 3*h) return;
    if ((!w0 || !w1) && (a === 0 || b === 255 || l0 === 0 || l1 === 0 || r0 === 255 || r1 === 255)) return;
    if (best && h*(w0+w1)*BAND_SCALE**2/2 > best.score) return;
    encoded[0] = a; encoded[1] = encoded[2] = encoded[3] = b;
    encoded[4] = l0; encoded[5] = r0; encoded[6] = l1; encoded[7] = r1;
    const atZero = decodeTangramTriangles(encoded);
    const area = atZero.reduce((sum,[a,b,c]) => sum + cross(a,b,c)/2, 0);
    if (best && area > best.score + 1e-14) return;
    // Include seam mitering in the two-byte outer-tip limit.
    if (!w1 && Math.max(...atZero[0].map(p => bandCode(p[1]))) > left.at(-1)![0]+2) return;
    if (!w0 && Math.min(...atZero[0].map(p => bandCode(p[1]))) < left[0][0]-2) return;
    if (!atZero.every(tri => validTriangle(triangleMetrics(tri), 0))) return;
    const at48 = decodeTangramTriangles(encoded, GUARD_48);
    if (!at48.every(tri => validTriangle(triangleMetrics(tri), GUARD_48))) return;
    for (const g of [MAX_TESTED_GUARD, CUTOUT_SEAM_PAD, GUARD_24]) {
      if (!decodeTangramTriangles(encoded,g).every(tri => validTriangle(triangleMetrics(tri),g))) return;
    }
    const rasterCost = 0.35*proxy(at48,48) + 0.65*proxy(decodeTangramTriangles(encoded, GUARD_128),128);
    if (best && Math.abs(area-best.score) <= 1e-14 && rasterCost >= best.rasterCost &&
        !(crown && w1 < best.x[3] - best.x[2])) return;
    best = { y0: a, y1: b, x: [l0,r0,l1,r1], score: area, rasterCost };
  }
  if (crown) {
    // A vertical crown tangent can tie a sloping one after byte rounding. Rotate about
    // mid-height to narrow the roof at equal area, stopping at the first support contact.
    const [l0, r0, l1, r1] = crown.x, h = y1 - y0;
    for (let step = 1; step <= l0 && step < r1 - l1; step++) {
      const base = l0 - step, tip = l1 + step;
      if (left.some(([y, outward]) => base + (tip - base) * (y - y0) / h > -outward)) break;
      tryBand(y0, y1, base, r0, tip, r1);
    }
    return best;
  }
  const low = Math.floor(minX), high = Math.ceil(maxX);
  function edges(hull: Point[], sign: number, vertical: number) {
    const result: Point[] = [[vertical, vertical]];
    for (let i = 1; i < hull.length; i++) {
      const [y,x] = hull[i-1], [top,v] = hull[i];
      const slope = (v-x)/(top-y);
      if (Math.abs(slope) > 3 + 1/(y1-y0)) continue;
      const a = sign * Math.ceil(x+(y0-y)*slope), b = sign * Math.ceil(x+(y1-y)*slope);
      if (a < 0 || b < 0 || a > 255 || b > 255 || result.some(p => p[0] === a && p[1] === b)) continue;
      result.push([a,b]);
    }
    return result.sort((a,b) => sign*(a[0]+a[1]-b[0]-b[1]));
  }
  const leftEdges = edges(left,-1,low), rightEdges = edges(right,1,high);
  for (const [l0,l1] of leftEdges) for (const [r0,r1] of rightEdges) tryBand(y0,y1,l0,r0,l1,r1);
  // Widen a tall trunk just enough to satisfy the decoded diagonal's angle.
  const width = Math.max(high-low, Math.ceil((y1-y0+1)*Math.tan(Math.PI/10)));
  const x = clamp(Math.floor((low+high-width)/2), 0, 255-width);
  tryBand(y0,y1,x,x+width,x,x+width);
  if (!best && allowBotApex && allowTopApex) {
    // A very flat support may also need extra height. A square always passes.
    const side = Math.max(y1-y0, high-low);
    const x = clamp(Math.floor((low+high-side)/2),0,255-side);
    const y = clamp(Math.floor((y0+y1-side)/2),0,255-side);
    tryBand(y,y+side,x,x+side,x,x+side);
  }

  function apex(top: boolean) {
    const base = top ? y0 : y1, end = top ? y1 : y0, sign = top ? 1 : -1;
    const extreme = top ? Math.min(255, Math.floor(left.at(-1)![0]+2)) : Math.max(0, Math.ceil(left[0][0]-2));
    // For fixed apex height the required base width is piecewise linear in apex X.
    // Its breakpoints occur on supports through consecutive vertices of either hull.
    for (let tip = end; sign*(tip-extreme) <= 0; tip += sign) {
      const h = Math.abs(tip-base);
      let requiredWidth = 0;
      for (const [y,w] of widths) requiredWidth = Math.max(requiredWidth, w*h/Math.abs(tip-y));
      if (requiredWidth > 255 || (best && h*requiredWidth*BAND_SCALE**2/2 > best.score)) continue;
      const tipXs = new Set<number>();
      function add(x: number) {
        if (x >= 0 && x <= 255) { tipXs.add(Math.floor(x)); tipXs.add(Math.ceil(x)); }
      }
      add((minX+maxX)/2);
      for (const [hull, s] of [[left,-1],[right,1]] as const) {
        for (let i = 1; i < hull.length; i++) {
          const [y,x] = hull[i-1], [v,w] = hull[i];
          add(s*(x+(tip-y)*(w-x)/(v-y)));
        }
      }
      for (const tx of tipXs) {
        let l = Infinity, r = -Infinity;
        for (const [y,x] of left) l = Math.min(l, tx + (-x-tx)*(base-tip)/(y-tip));
        for (const [y,x] of right) r = Math.max(r, tx + (x-tx)*(base-tip)/(y-tip));
        if (!Number.isFinite(l) || !Number.isFinite(r)) continue;
        const a = Math.floor(l), b = Math.ceil(r);
        if (top) tryBand(base,tip,a,b,tx,tx);
        else tryBand(tip,base,tx,tx,a,b);
      }
    }
  }
  if (allowTopApex) apex(true);
  if (allowBotApex) apex(false);
  return best;
}

function fitTangram(spans: Span[], bytes: Uint8Array, horizon: boolean) {
  const first = clamp(Math.floor(bandCode(spans[0].y0-guard)), 0, 255);
  const last = clamp(Math.ceil(bandCode(spans.at(-1)!.y1+guard)), 0, 255);
  const padded = spans.map(s => ({ y0: bandCode(s.y0), y1: bandCode(s.y1),
    left: bandCode(s.left-guard), right: bandCode(s.right+guard) }));
  // Unpadded support area between byte heights is a lower bound for any decoded fit.
  const prefix = new Float64Array(256);
  for (let y = first; y < last; y++) {
    let area = 0;
    for (const s of spans) area += (s.right-s.left)*Math.max(0, Math.min(bandUV(y+1),s.y1)-Math.max(bandUV(y),s.y0));
    prefix[y+1] = prefix[y]+area;
  }
  const cache = new Map<number, BandFit | undefined>();
  function fit(a: number, b: number) {
    const key = 256*a+b;
    if (!cache.has(key)) cache.set(key, fitBand(padded,a,b,b === last,a === first));
    return cache.get(key);
  }
  const whole = fit(first,last);
  if (!whole) throw Error('Support cannot fit a certified Tangram bounding box.');
  let best = whole.score, chosen = [whole];
  let oneSplit = first, oneScore = Infinity;
  const finalists: {a: number; b: number; score: number}[] = [];
  function two(a: number) {
    if (a <= first || a >= last) return;
    const lo = fit(first,a), hi = fit(a,last);
    if (!lo || !hi) return;
    const score = lo.score+hi.score;
    if (score < oneScore) { oneSplit = a; oneScore = score; }
    if (score < best) { best = score; chosen = [lo,hi]; }
  }
  function three(a: number, b: number, coarse: boolean) {
    if (a <= first || b <= a || b >= last) return;
    const lo = fit(first,a), hi = fit(b,last);
    const limit = coarse && finalists.length < 4 ? Infinity : coarse ? finalists[3].score : best;
    if (!lo || !hi || lo.score+hi.score+prefix[b]-prefix[a] >= limit) return;
    const mid = fit(a,b);
    if (!mid) return;
    const score = lo.score+mid.score+hi.score;
    if (coarse && score < limit) {
      finalists.push({a,b,score});
      finalists.sort((x,y) => x.score-y.score);
      if (finalists.length > 4) finalists.pop();
    }
    if (score < best) { best = score; chosen = [lo,mid,hi]; }
  }
  for (let a = first+4; a < last; a += 4) {
    two(a);
    for (let b = a+4; b < last; b += 4) three(a,b,true);
  }
  const center = oneSplit;
  for (let a = center-3; a <= center+3; a++) two(a);
  for (const p of finalists) for (let a = p.a-3; a <= p.a+3; a++) for (let b = p.b-3; b <= p.b+3; b++) three(a,b,false);
  const top = chosen[chosen.length - 1];
  const [l0, r0, l1, r1] = top.x;
  if (horizon && l0 < r0 && l1 < r1 && Math.abs(l1 - l0) <= 1) {
    chosen[chosen.length - 1] = fitBand(padded, top.y0, top.y1, false, false, top) ?? top;
  }
  bytes.fill(0,0,16);
  bytes.fill(chosen.at(-1)!.y1,0,4);
  bytes[0] = chosen[0].y0;
  for (let i = 0; i < chosen.length; i++) {
    bytes[i+1] = chosen[i].y1;
    bytes.set(chosen[i].x,4*(i+1));
  }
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

function verify(spans: Span[], bytes: Uint8Array, shapes: ReturnType<typeof decodeShapes>, row: number, quality: LegacyQuality) {
  const atZero = decodeTangramTriangles(bytes);
  if (!bytes[3] || atZero.length < 1 || atZero.length > 6) throw Error(`Invalid active triangle count at row ${row}: ${atZero.length}`);
  quality.activeTriangles += atZero.length;
  quality.minActiveTriangles = Math.min(quality.minActiveTriangles, atZero.length);
  quality.totalRows++;
  // On each side of the pad breakpoint, coordinates divided by band height
  // interpolate between the normalized end shapes. The side slopes are fixed
  // and diagonal direction is monotone. Each squared edge / double area is
  // quadratic-over-positive-linear and convex. Both worst cases are endpoints.
  for (const [g,key] of [[0,'minAngleDeg'],[GUARD_48,'minAngleGuard48Deg'],[GUARD_24,'minAngleGuard24Deg'],
    [CUTOUT_SEAM_PAD,'minAngleRuntimeGuardDeg'],[MAX_TESTED_GUARD,'minAngleRuntimeGuardDeg']] as const) {
    for (const polygon of g ? decodeTangramPolygons(bytes,g) : shapes.tangram) {
      for (let i = 0; i < polygon.length; i++) {
        const [x,y] = polygon[i], [u,v] = polygon[(i+1) % polygon.length];
        const height = Math.abs(v-y);
        // Horizontal caps have no slope limit. Allow roundoff of the decoded coordinates.
        if (height > 1e-12 && Math.abs(u-x) > 3*height + 1e-12)
          throw Error(`Tangram row ${row}, guard ${g}: exterior slope ${Math.abs((u-x)/(v-y))}`);
      }
    }
    for (const tri of g ? decodeTangramTriangles(bytes,g) : atZero) {
      const m = triangleMetrics(tri);
      const angle = Math.asin(clamp(m.sin,-1,1))*180/Math.PI;
      if (!validTriangle(m,g)) throw Error(`Tangram row ${row}, guard ${g}: angle ${angle}, aspect ${m.aspect}, signed double area ${m.twiceArea}`);
      quality[key] = Math.min(quality[key], angle);
      quality.minAngleRuntimeGuardDeg = Math.min(quality.minAngleRuntimeGuardDeg,angle);
      quality.maxAspect = Math.max(quality.maxAspect, m.aspect);
    }
  }
  for (let i = 0; i < 3; i++) {
    const h = bytes[i+1]-bytes[i], p = 4*(i+1);
    if (!h) continue;
    const slope = Math.max(Math.abs(bytes[p+2]-bytes[p]), Math.abs(bytes[p+3]-bytes[p+1]))/h;
    if (slope > 3) throw Error(`Tangram row ${row}, band ${i}: exterior slope ${slope}`);
    quality.maxSlope = Math.max(quality.maxSlope, slope);
  }
  const inside = (poly: Polygon, p: Point, skip = -1) =>
    poly.every((a, i) => i === skip || cross(a, poly[(i + 1) % poly.length], p) >= -1e-12);
  for (const method of ['tangram', 'strips'] as const) {
    const shapesByY = shapes[method];
    const seams = method === 'tangram' ? [bandUV(bytes[1]),bandUV(bytes[2])] : [];
    const levels = [...new Set(seams.concat(shapesByY.flatMap(p => [p[0][1], p[2][1]])))].sort((a,b) => a-b);
    for (const { y0, y1, left, right } of spans) {
      const cuts = [y0, ...levels.filter(y => y > y0 && y < y1), y1];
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

export { CUTOUT_ROW_COUNT };

export function prepareAtlas(species: SpeciesId) {
  const { albedoBytes, normalDepthBytes } = cpuBakeAtlases(species);
  const certificate = atlasCertificate(albedoBytes, normalDepthBytes);
  for (const [offset, low, high] of referenceDepth[species]) {
    certificate[offset + 2] = Math.min(certificate[offset + 2], low);
    certificate[offset + 3] = Math.max(certificate[offset + 3], high);
  }
  return { albedoBytes, normalDepthBytes, certificate };
}

type LegacyQuality = Required<Omit<TangramQualitySummary, 'certifiedModes' | 'fineCertificateBytes'>>;
function emptyQuality(): LegacyQuality {
  return { minAngleDeg: 90, minAngleGuard48Deg: 90, minAngleGuard24Deg: 90,
    minAngleRuntimeGuardDeg: 90, maxTestedGuard: MAX_TESTED_GUARD, minActiveTriangles: 6, verifiedMsaaSamples: 4,
    maxAspect: 0, maxSlope: 0, sliverCount: 0, activeTriangles: 0, totalRows: 0 };
}

export function bakeRows(species: SpeciesId, atlas: ReturnType<typeof prepareAtlas>, slot: number, stride: number) {
  const frames = frameBases.map((_, i) => frameIntervals(atlas.certificate, i));
  const bytes = new Uint8Array(Math.ceil((CUTOUT_ROW_COUNT-slot)/stride) * CUTOUT_LUT_WIDTH * 4);
  const quality = emptyQuality();
  const examples = [];
  let totalArea = 0, totalSupport = 0, apexRows = 0;
  const horizon = { far: { rows: 0, tangram: 0, far1: 0, strips: 0, star: 0 }, near: { rows: 0, tangram: 0, far1: 0, strips: 0, star: 0 } };
  for (let row = slot; row < CUTOUT_ROW_COUNT; row += stride) {
    const { frameIndices } = cutoutRowView(row);
    const pole = isHemiBasisRow(row);
    const bases = frameIndices.map(i => frameBases[i]);
    const pose = row < CUTOUT_UPPER_ROWS ? viewDomain(row, bases) : horizonDomain(row, bases);
    const spans = certifiedSupport(frameIndices.map(i => frames[i]), pose, pole);
    if (!spans.length) throw Error(`Empty cutout support at row ${row}`);
    const start = ((row-slot)/stride) * CUTOUT_LUT_WIDTH * 4;
    const target = bytes.subarray(start, start + CUTOUT_LUT_WIDTH * 4);
    fitTangram(spans, target, row >= CUTOUT_UPPER_ROWS);
    fitFar(convexHull(clippedPoints(spans)), target);
    fitStrips(spans, target, pole);
    fitStar(spans, target);
    const shapes = decodeShapes(target, pole);
    verify(spans, target, shapes, row, quality);
    const area = 100 * shapes.tangram.reduce((sum,p) => sum + polygonArea(p),0);
    if (shapes.tangram.some(p => p.length === 3)) apexRows++;
    totalArea += area;
    const supportPct = 100 * spans.reduce((sum,s) => sum + (s.y1-s.y0)*(s.right-s.left),0);
    totalSupport += supportPct;
    if ((species === 'broadleaf' && [386,390,782,248,642].includes(row)) || (species === 'conifer' && row === 248)) {
      const tris = decodeTangramTriangles(target);
      examples.push({ row, areaPct: area, supportPct, activeTriangles: tris.length,
        minAngleDeg: Math.min(...tris.map(t => Math.asin(triangleMetrics(t).sin)*180/Math.PI)),
        crownY: Math.max(...shapes.tangram.flat().map(p => p[1])), supportTopY: spans.at(-1)!.y1,
        trunkBaseWidth: (target[5]-target[4])*BAND_SCALE,
        trunkTopWidth: (target[7]-target[6])*BAND_SCALE, trunkTopY: bandUV(target[1]) });
    }
    if (row >= CUTOUT_UPPER_ROWS) {
      const tier = horizon[horizonRowSegment(row).near ? 'near' : 'far'];
      tier.rows++;
      for (const method of ['tangram', 'far1', 'strips', 'star'] as const) {
        tier[method] += 100 * shapes[method].reduce((sum, p) => sum + polygonArea(p), 0);
      }
    }
  }
  const coverage = denseHoldout(bytes,atlas.albedoBytes,atlas.normalDepthBytes,slot,stride);
  return { slot, bytes, quality, examples, totalArea, totalSupport, apexRows, horizon, coverage };
}

export function bakeSpecies(species: SpeciesId, atlas = prepareAtlas(species),
  chunks = [bakeRows(species,atlas,0,1)]) {
  const bytes = new Uint8Array(CUTOUT_ROW_COUNT * CUTOUT_LUT_WIDTH * 4);
  const quality = emptyQuality();
  const stats = { meanAreaPct: 0, certifiedSupportPct: 0, apexRows: 0, examples: chunks.flatMap(chunk => chunk.examples),
    horizon: {far: {rows: 0, tangram: 0, far1: 0, strips: 0, star: 0}, near: {rows: 0, tangram: 0, far1: 0, strips: 0, star: 0}} };
  const coverage = { ...chunks[0].coverage };
  const coverageKeys = Object.keys(coverage) as (keyof typeof coverage)[];
  for (const key of coverageKeys) coverage[key] = 0;
  const width = CUTOUT_LUT_WIDTH*4, stride = chunks.length;
  for (let slot = 0; slot < stride; slot++) {
    const chunk = chunks[slot];
    if (chunk.slot !== slot || chunk.quality.totalRows !== Math.ceil((CUTOUT_ROW_COUNT-slot)/stride) ||
      chunk.bytes.length !== chunk.quality.totalRows*width) throw Error('Incomplete cutout row chunk');
    for (let row = slot, i = 0; row < CUTOUT_ROW_COUNT; row += stride, i += width)
      bytes.set(chunk.bytes.subarray(i,i+width),row*width);
    for (const key of coverageKeys) coverage[key] += chunk.coverage[key];
    for (const key of ['minAngleDeg','minAngleGuard48Deg','minAngleGuard24Deg','minAngleRuntimeGuardDeg','minActiveTriangles'] as const)
      quality[key] = Math.min(quality[key], chunk.quality[key]);
    for (const key of ['maxAspect','maxSlope'] as const) quality[key] = Math.max(quality[key],chunk.quality[key]);
    for (const key of ['activeTriangles','sliverCount','totalRows'] as const) quality[key] += chunk.quality[key];
    stats.meanAreaPct += chunk.totalArea/CUTOUT_ROW_COUNT;
    stats.apexRows += chunk.apexRows;
    stats.certifiedSupportPct += chunk.totalSupport/CUTOUT_ROW_COUNT;
    for (const tier of ['far','near'] as const) for (const k of ['rows','tangram','far1','strips','star'] as const)
      stats.horizon[tier][k] += chunk.horizon[tier][k];
  }
  if (quality.totalRows !== CUTOUT_ROW_COUNT) throw Error(`Incomplete ${species} bake: ${quality.totalRows} certified rows`);
  for (const tier of Object.values(stats.horizon)) {
    for (const method of ['tangram','far1','strips','star'] as const) tier[method] /= tier.rows;
  }
  stats.examples.sort((a,b) => a.row-b.row);
  return { bytes, certificate: atlas.certificate, coverage, quality, stats };
}

export function prepareContinuousAtlas(species: SpeciesId, liveAlpha: Uint8Array, liveDepth: Uint8Array) {
  const atlas = prepareAtlas(species);
  for (const [a, d] of [[atlas.albedoBytes, atlas.normalDepthBytes], [liveAlpha, liveDepth]]) {
    if (!validateAtlasCertificate(a, d, atlas.certificate).every(Boolean)) throw Error(species + ' coarse atlas rejected');
  }
  // The broad legacy envelope also covers other rasterizers. At a silhouette
  // block use the two captured texel masks directly. The runtime validates
  // this very certificate before using either the new or the legacy meshes.
  for (let by = 0, i = 0; by < CERT_SIZE; by++) for (let bx = 0; bx < CERT_SIZE; bx++, i += 4) {
    let mask = 0, lo = 255, hi = 0;
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
      const p = 4 * ((4 * by + y) * ATLAS_SIZE + 4 * bx + x) + 3;
      if (atlas.albedoBytes[p] || liveAlpha[p]) mask |= 1 << (4 * y + x);
      lo = Math.min(lo, atlas.normalDepthBytes[p], liveDepth[p]);
      hi = Math.max(hi, atlas.normalDepthBytes[p], liveDepth[p]);
    }
    atlas.certificate[i] = mask & 255;
    atlas.certificate[i + 1] = mask >> 8;
    atlas.certificate[i + 2] = Math.max(atlas.certificate[i + 2], lo - 1);
    atlas.certificate[i + 3] = Math.min(atlas.certificate[i + 3], hi + 1);
  }
  for (const [a, d] of [[atlas.albedoBytes, atlas.normalDepthBytes], [liveAlpha, liveDepth]]) {
    if (!validateAtlasCertificate(a, d, atlas.certificate).every(Boolean)) throw Error(species + ' silhouette atlas rejected');
  }
  return { ...atlas, fine: selectFineBlocks(atlas.albedoBytes, atlas.normalDepthBytes, liveAlpha, liveDepth, atlas.certificate) };
}
type ContinuousAtlas = ReturnType<typeof prepareContinuousAtlas>;
function proofFrame(atlas: ContinuousAtlas, tile: number, cache = warpCache()) {
  const coarse = frameIntervals(atlas.certificate, tile);
  const a = coarse.alpha.slice(), lo = new Uint8Array(a.length), hi = new Uint8Array(a.length);
  const blocks = CERT_TILE_SIZE ** 2, offset = tile * blocks;
  const alphaId = new Int32Array(blocks), depthId = new Int32Array(blocks);
  for (let y = 0; y < TILE_SIZE; y++) for (let x = 0; x < TILE_SIZE; x++) {
    const b = (y >> 2) * CERT_TILE_SIZE + (x >> 2), p = y * TILE_SIZE + x;
    lo[p] = coarse.levels[0].lo[b]; hi[p] = coarse.levels[0].hi[b];
  }
  const pixel = (b: number, i: number) => ((b >> 6) * 4 + (i >> 2)) * TILE_SIZE + (b % 64) * 4 + (i & 3);
  for (const record of atlas.fine.fineAlpha) {
    const b = record.blockId - offset;
    if (b < 0 || b >= blocks) continue;
    alphaId[b] = record.blockId + 1;
    for (let i = 0; i < 16; i++) a[pixel(b, i)] = Math.min(a[pixel(b, i)], FINE_ALPHA_CAPS[record.codes[i]]);
  }
  for (const record of atlas.fine.fineDepth) {
    const b = record.blockId - offset;
    if (b < 0 || b >= blocks) continue;
    depthId[b] = -record.blockId - 1;
    for (let i = 0; i < 16; i++) {
      const j = 2 * (record.mode === 1 ? i : ((i >> 2) & 2) + ((i >> 1) & 1)), p = pixel(b, i);
      lo[p] = Math.max(lo[p], record.bounds[j]); hi[p] = Math.min(hi[p], record.bounds[j + 1]);
    }
  }
  return { coarse, a, lo, hi, alphaId, depthId, tile, cache, patchDepth: new Uint32Array(TILE_SIZE ** 2) };
}
type ProofFrame = ReturnType<typeof proofFrame>;
const interp = (data: Uint8Array, p: number, dx: number, dy: number) => {
  const q = p + TILE_SIZE;
  return (1 - dy) * ((1 - dx) * data[p] + dx * data[p + 1]) + dy * ((1 - dx) * data[q] + dx * data[q + 1]);
};

// Each clipped bilinear cell has extrema at intersections of the grid with the
// rectangle and at its corners. Expand filter coordinates by a full D3D11
// subtexel (8 fraction bits); the weighted alpha sum reserves another byte.
const samplePad = guard + 1 / (256 * TILE_SIZE);
function fineRange(f: ProofFrame, depth: boolean, u: number, U: number, v: number, V: number, initial: number) {
  const x = texel(u - samplePad), X = texel(U + samplePad), y = texel(v - samplePad), Y = texel(V + samplePad);
  const ix = Math.floor(x), iX = Math.floor(X), iy = Math.floor(y), iY = Math.floor(Y);
  if ((iX - ix + 1) * (iY - iy + 1) > 64) return initial;
  const ids = depth ? f.depthId : f.alphaId;
  let any = false;
  for (let j = iy >> 2; !any && j <= ((iY + 1) >> 2); j++) for (let i = ix >> 2; i <= ((iX + 1) >> 2); i++) {
    if (ids[j*CERT_TILE_SIZE+i]) { any = true; break; }
  }
  if (!any) return initial;
  let low = 255, high = 0;
  const maxima = depth ? f.hi : f.a;
  for (let py = y; ; py = Math.min(Y, Math.floor(py) + 1)) {
    const j = Math.floor(py), dy = py - j;
    for (let px = x; ; px = Math.min(X, Math.floor(px) + 1)) {
      const i = Math.floor(px), dx = px - i, p = j * TILE_SIZE + i;
      high = Math.max(high, interp(maxima, p, dx, dy));
      if (depth) low = Math.min(low, interp(f.lo, p, dx, dy));
      if (px === X) break;
    }
    if (py === Y) break;
  }
  const value = depth ? (Math.max(initial >> 8, Math.max(0, Math.floor(low) - 1)) * 256 +
    Math.min(initial & 255, Math.min(255, Math.ceil(high) + 1))) : Math.min(initial, high);
  return value;
}

// For P=xR+yU and a frame axis A, S=A.E-k*A.P. Above the floor,
// N=(AxF).(PxE) cancels both k terms before interval evaluation.
function shiftedAlpha(frame: ProofFrame, p: Projection, x: number, X: number, y: number, Y: number, k: number, K: number, detailed: boolean, subtexel: boolean) {
  const z = affineLow(p.f.r, p.f.u, x, X, y, Y) - guard, Z = affineHigh(p.f.r, p.f.u, x, X, y, Y) + guard;
  const rawL = p.f.e[0] - productHigh(k, K, z, Z) - guard, rawH = p.f.e[1] - productLow(k, K, z, Z) + guard;
  const l = Math.max(rawL, 0.15 * k - guard), L = Math.max(rawH, 0.15 * K + guard);
  if (l < 1e-4) return 255;
  const floored = rawL <= 0.15 * K + guard;
  const ratioLow = (n: number) => 0.5 * n / (n < 0 ? l : L);
  const ratioHigh = (n: number) => 0.5 * n / (n > 0 ? l : L);
  function axis(axis: Axis, coeff: [Range, Range]) {
    const ap = affineLow(axis.r, axis.u, x, X, y, Y) - guard, AP = affineHigh(axis.r, axis.u, x, X, y, Y) + guard;
    const s = axis.e[0] - productHigh(k, K, ap, AP) - guard, S = axis.e[1] - productLow(k, K, ap, AP) + guard;
    const h = ratioLow(s), H = ratioHigh(S);
    const n = affineLow(coeff[0], coeff[1], x, X, y, Y) - guard, N = affineHigh(coeff[0], coeff[1], x, X, y, Y) + guard;
    const u = 0.5 + (floored ? 0.5 * ap - productHigh(h, H, z, Z) : ratioLow(n)) - guard;
    const U = 0.5 + (floored ? 0.5 * AP - productLow(h, H, z, Z) : ratioHigh(N)) + guard;
    return { ap, AP, s, S, h, H, n, N, u, U };
  }
  const a = axis(p.r, p.x), b = axis(p.u, p.y);
  if (outsideTile(a.u, a.U, b.u, b.U)) return 0;
  // A tap after a rejected base UV never reaches the depth sampler.
  const u = Math.max(-guard, a.u), U = Math.min(1 + guard, a.U), v = Math.max(-guard, b.u), V = Math.min(1 + guard, b.U);
  let depth = depthRange(frame.coarse, u - samplePad, U + samplePad, v - samplePad, V + samplePad);
  if (detailed) depth = fineRange(frame, true, u, U, v, V, depth);
  const d = 2 * (depth >> 8) / 255 - 1 - 2 / 255, D = 2 * (depth & 255) / 255 - 1 + 2 / 255;
  function shifted(q: ReturnType<typeof axis>): Range {
    const shift = MAX_PARALLAX_SHIFT;
    // Clamping an offset equals clamping the coupled shifted coordinate
    // between base-shift and base+shift. Both forms contain the same point.
    const raw = floored ? 0.5 * q.ap + productLow(q.h, q.H, d - Z, D - z) : ratioLow(q.n + productLow(d, D, q.s, q.S));
    const RAW = floored ? 0.5 * q.AP + productHigh(q.h, q.H, d - Z, D - z) : ratioHigh(q.N + productHigh(d, D, q.s, q.S));
    return [Math.max(q.u + clamp(productLow(q.h, q.H, d, D), -shift, shift),
      clamp(0.5 + raw, q.u - shift, q.u + shift)) - guard,
    Math.min(q.U + clamp(productHigh(q.h, q.H, d, D), -shift, shift),
      clamp(0.5 + RAW, q.U - shift, q.U + shift)) + guard];
  }
  const [s, S] = shifted(a), [t, T] = shifted(b);
  if (outsideTile(s, S, t, T)) return 0;
  function alphaIn(s: number, S: number, t: number, T: number) {
    if (outsideTile(s, S, t, T)) return 0;
    const coarse = maxAlpha(frame.coarse, s - samplePad, S + samplePad, t - samplePad, T + samplePad);
    return coarse && detailed ? fineRange(frame, false, s, S, t, T, coarse) : coarse;
  }
  const alpha = alphaIn(s, S, t, T);
  if (!alpha || !detailed || (D - d) * Math.max(Math.abs(a.h), Math.abs(a.H), Math.abs(b.h), Math.abs(b.H)) < 2 / TILE_SIZE) return alpha;
  // At a base-plane intersection u, the ray slope is (E.r - k*(2u-1))/(2E.f).
  // This eliminates the shared card position from the numerator and denominator.
  // When the shader's denominator floor is active the original slope still encloses it.
  function slopes(q: typeof a, axis: Axis, l: number, h: number): Range {
    if (floored || p.f.e[0] <= guard) return [q.h, q.H];
    const n = axis.e[0] - productHigh(k, K, 2*l-1, 2*h-1) - 4*guard;
    const N = axis.e[1] - productLow(k, K, 2*l-1, 2*h-1) + 4*guard;
    return [Math.max(q.h, 0.5*n/(n<0 ? p.f.e[0] : p.f.e[1])-guard),
      Math.min(q.H, 0.5*N/(N>0 ? p.f.e[0] : p.f.e[1])+guard)];
  }
  const i = clamp(Math.floor(u*TILE_SIZE),0,255), I = clamp(Math.floor(U*TILE_SIZE),0,255);
  const j = clamp(Math.floor(v*TILE_SIZE),0,255), J = clamp(Math.floor(V*TILE_SIZE),0,255);
  if ((I-i+1)*(J-j+1) > 160) return alpha;
  const [hx,Hx] = slopes(a,p.r,u,U), [hy,Hy] = slopes(b,p.u,v,V);
  const ax = Math.floor(hx*128), bx = Math.ceil(Hx*128), ay = Math.floor(hy*128), by = Math.ceil(Hy*128);
  if (ax < -256 || ay < -256 || bx-ax >= 64 || by-ay >= 64) return alpha;
  if (ax > 255 || ay > 255 || bx < ax || by < ay) return alpha;
  const slopesKey = (((ax+256)*512+ay+256)*64+bx-ax)*64+by-ay;
  let best = 0;
  patches: for (let y = j; y <= J; y++) for (let x = i; x <= I; x++) {
    best = Math.max(best, warpedPatch(frame,x,y,ax,bx,ay,by,slopesKey));
    if (best >= alpha) break patches;
  }
  if (!subtexel || !best || X-x > 4.01/1024 || K-k > 0.04 || u-samplePad < TILE_GUTTER/TILE_SIZE ||
      v-samplePad < TILE_GUTTER/TILE_SIZE || U+samplePad > 1-TILE_GUTTER/TILE_SIZE ||
      V+samplePad > 1-TILE_GUTTER/TILE_SIZE) return Math.min(best,alpha);
  // On one bilinear depth patch, baseUV + slope*depth is multi-affine.
  // Its extrema occur at the corners, for the two slope bounds and the two
  // validated depth fields. Enclose each patch before taking their union.
  const lx=texel(u-samplePad), rx=texel(U+samplePad), ly=texel(v-samplePad), ry=texel(V+samplePad);
  if ((Math.ceil(rx)-Math.floor(lx))*(Math.ceil(ry)-Math.floor(ly)) > 48) return Math.min(best,alpha);
  const ceiling = Math.min(best,alpha);
  best=0;
  for (let j=Math.floor(ly); j<=Math.floor(ry); j++) for (let i=Math.floor(lx); i<=Math.floor(rx); i++) {
    const x0=Math.max(lx,i), x1=Math.min(rx,i+1), y0=Math.max(ly,j), y1=Math.min(ry,j+1);
    let L=Infinity,R=-Infinity,B=Infinity,top=-Infinity;
    for (let c=0;c<4;c++) {
      const px=c&1 ? x1 : x0, py=c&2 ? y1 : y0, at=j*TILE_SIZE+i;
      const lo=2*interp(frame.lo,at,px-i,py-j)/255-1-2/255, hi=2*interp(frame.hi,at,px-i,py-j)/255-1+2/255;
      const sx=(px+.5)/TILE_SIZE, sy=(py+.5)/TILE_SIZE;
      L=Math.min(L,sx+productLow(hx,Hx,lo,hi));R=Math.max(R,sx+productHigh(hx,Hx,lo,hi));
      B=Math.min(B,sy+productLow(hy,Hy,lo,hi));top=Math.max(top,sy+productHigh(hy,Hy,lo,hi));
    }
    const bounded=(a:number,p:number)=>clamp(a,(p+.5)/TILE_SIZE-MAX_PARALLAX_SHIFT,(p+.5)/TILE_SIZE+MAX_PARALLAX_SHIFT);
    const error=samplePad+guard;
    const minX=Math.max(s,bounded(L,x0)-error), maxX=Math.min(S,bounded(R,x1)+error);
    const minY=Math.max(t,bounded(B,y0)-error), maxY=Math.min(T,bounded(top,y1)+error);
    if(minX<=maxX && minY<=maxY) best=Math.max(best,alphaIn(minX,maxX,minY,maxY));
    if(best>=ceiling) return ceiling;
  }
  return best;
}

// Conservative alpha for a full base-UV texel patch and two outward-rounded slope intervals.
// Caching the complete domain makes the answer independent of which card box visits it first.
function warpCache() {
  const keys = new Float64Array(1 << 17).fill(-1);
  return { keys, alpha: new Uint8Array(keys.length) };
}
function warpedPatch(f: ProofFrame, x: number, y: number, ax: number, bx: number, ay: number, by: number, slopesKey: number) {
  const index = y*TILE_SIZE+x, cell = f.tile*65536+index, key = slopesKey*4194304 + cell;
  const slot = (Math.imul(slopesKey ^ (slopesKey >>> 16),0x9e3779b1) ^ Math.imul(cell,0x85ebca6b)) >>> 15;
  if (f.cache.keys[slot] === key) return f.cache.alpha[slot];
  const u = x/TILE_SIZE-guard, U = (x+1)/TILE_SIZE+guard;
  const v = y/TILE_SIZE-guard, V = (y+1)/TILE_SIZE+guard;
  let bound = f.patchDepth[index];
  if (!bound) {
    const l=texel(u-samplePad), r=texel(U+samplePad), b=texel(v-samplePad), t=texel(V+samplePad);
    let lo=255, hi=0;
    for (let py=b;;py=Math.min(t,Math.floor(py)+1)) {
      for (let px=l;;px=Math.min(r,Math.floor(px)+1)) {
        const i=Math.floor(px), j=Math.floor(py), at=j*TILE_SIZE+i;
        lo=Math.min(lo,interp(f.lo,at,px-i,py-j)); hi=Math.max(hi,interp(f.hi,at,px-i,py-j));
        if(px===r) break;
      }
      if(py===t) break;
    }
    bound = 1 + 256*clamp(Math.floor(lo),0,255) + clamp(Math.ceil(hi),0,255);
    f.patchDepth[index]=bound;
  }
  const low = 2*((bound-1)>>8)/255-1-2/255, high=2*((bound-1)&255)/255-1+2/255;
  const h=ax/128,H=bx/128,k=ay/128,K=by/128;
  const slices=Math.min(12, Math.max(1,Math.ceil((high-low)*TILE_SIZE*Math.min(Math.max(-h,H),Math.max(-k,K)))));
  let value=0;
  for(let n=0;n<slices;n++){
    const d=low+(high-low)*n/slices,D=low+(high-low)*(n+1)/slices;
    const offset=(v:number)=>clamp(v,-MAX_PARALLAX_SHIFT,MAX_PARALLAX_SHIFT);
    const x0=u+offset(productLow(h,H,d,D))-guard, x1=U+offset(productHigh(h,H,d,D))+guard;
    const y0=v+offset(productLow(k,K,d,D))-guard, y1=V+offset(productHigh(k,K,d,D))+guard;
    if(!outsideTile(x0,x1,y0,y1)) value=Math.max(value,maxAlpha(f.coarse,x0-samplePad,x1+samplePad,y0-samplePad,y1+samplePad));
    if(value>=255) break;
  }
  f.cache.keys[slot] = key;
  f.cache.alpha[slot] = Math.min(255, Math.ceil(value));
  return f.cache.alpha[slot];
}

function angularCover(row: number, n: number, bases: Basis[], limits?: Range) {
  const poses: Pose[] = [];
  if (row >= TANGRAM_UPPER_ROWS) {
    const minSin = CUTOUT_MIN_SIN - 2 * CUTOUT_VIEW_EPSILON;
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) poses.push(horizonDomain(row, bases,
      { t0: a / n, t1: (a + 1) / n, sin: [minSin * (b + 1) / n, minSin * b / n] }));
  } else {
    const w = (i: number, j: number): Weights => [1 - (i + j) / n, i / n, j / n];
    for (let i = 0; i < n; i++) for (let j = 0; j < n - i; j++) {
      poses.push(viewDomain(row, bases, { upper: [w(i, j), w(i + 1, j), w(i, j + 1)] }, limits));
      if (i + j + 1 < n) poses.push(viewDomain(row, bases, { upper: [w(i + 1, j), w(i + 1, j + 1), w(i, j + 1)] }, limits));
    }
  }
  return poses;
}


const frozenDirection = new THREE.Vector3(0.42214978036841666, 0.7328310297614472, 0.5336180701153911);
const frozenInverse = 0.3285331926342575;
function representative(row: number, limits?: Range) {
  const view = tangramRowView(row);
  const inverse = limits ? 0.5 * (1 / limits[0] + 1 / limits[1]) : row < TANGRAM_UPPER_ROWS_PER_TIER || (row >= TANGRAM_UPPER_ROWS && !tangramHorizonRowSegment(row).near)
    ? 0.5 / CUTOUT_FAR : 0.5 * (1 / CUTOUT_FAR + 1 / CUTOUT_NEAR);
  if (row < TANGRAM_UPPER_ROWS) return { dir: octUVToDir(view.gridU / ATLAS_CELLS, view.gridV / ATLAS_CELLS), inverse };
  const { start, end } = tangramHorizonRowSegment(row), uv = start.lerp(end, 0.5);
  const dir = octUVToDir(uv.x, uv.y).multiplyScalar(Math.sqrt(1 - (CUTOUT_MIN_SIN / 2) ** 2));
  dir.y = CUTOUT_MIN_SIN / 2;
  return { dir, inverse };
}

function physicalSamples(row: number, dir: THREE.Vector3, inverse: number, alpha: Uint8Array, depth: Uint8Array, size: number, nearSplitR?: number) {
  const k = inverse / radiusInCard, view = selectViewTriangle(dir, 4);
  const signed = dir.clone().normalize(), forward = dir.clone().setY(Math.max(0, dir.y)).normalize();
  const upright = uprightCardBasis(forward), basis = isHemiBasisTangramRow(row, nearSplitR) ? hemiOctaBasis(forward) : upright;
  const samples = new Float32Array(size ** 2);
  const read = (data: Uint8Array, tile: number, s: number, t: number) => {
    const x = texel(s), y = texel(t), ix = Math.floor(x), iy = Math.floor(y), dx = x - ix, dy = y - iy;
    const px = tile % ATLAS_GRID * TILE_SIZE + ix, py = (tile >> 3) * TILE_SIZE + iy;
    const p = (py * ATLAS_SIZE + px) * 4 + 3, q = p + 4 * ATLAS_SIZE;
    return (1 - dy) * ((1 - dx) * data[p] + dx * data[p + 4]) + dy * ((1 - dx) * data[q] + dx * data[q + 4]);
  };
  for (let i = 0; i < 3; i++) {
    const tile = view.frameIndices[i], frame = frameBases[tile], weight = view.weights[i];
    if (weight <= 0) continue;
    const proj = (v: THREE.Vector3) => [v.dot(upright.right), v.dot(upright.up), v.dot(signed)];
    const f = proj(frame.forward), r = proj(frame.right), u = proj(frame.up);
    for (let j = 0; j < size; j++) for (let h = 0; h < size; h++) {
      const x = (h + 0.5) * 2 / size - 1, y = (j + 0.5) * 2 / size - 1;
      const z = x * f[0] + y * f[1], ap = x * r[0] + y * r[1], bp = x * u[0] + y * u[1];
      const factor = 0.5 / Math.max(f[2] - k * z, 0.15 * k);
      const sx = (r[2] - k * ap) * factor, sy = (u[2] - k * bp) * factor;
      const a = 0.5 + 0.5 * ap - z * sx, b = 0.5 + 0.5 * bp - z * sy;
      if (a < 0 || a > 1 || b < 0 || b > 1) continue;
      const d = 2 * read(depth, tile, a, b) / 255 - 1;
      const s = a + clamp(sx * d, -MAX_PARALLAX_SHIFT, MAX_PARALLAX_SHIFT), t = b + clamp(sy * d, -MAX_PARALLAX_SHIFT, MAX_PARALLAX_SHIFT);
      if (s >= 0 && s <= 1 && t >= 0 && t <= 1) samples[j * size + h] += weight * read(alpha, tile, s, t);
    }
  }
  const witnesses: FitWitness[] = [];
  const xx = basis.right.dot(upright.right), xy = basis.right.dot(upright.up), yx = basis.up.dot(upright.right), yy = basis.up.dot(upright.up);
  for (let i = 0; i < samples.length; i++) if (samples[i] >= A2C_ALPHA_MIN * 255) {
    const x = (i % size + 0.5) / size - 0.5, y = (Math.floor(i / size) + 0.5) / size - 0.5;
    witnesses.push({ x: 0.5 + xx * x + xy * y, y: 0.5 + yx * x + yy * y });
  }
  return witnesses;
}

function continuousSupport(row: number, fr: ProofFrame[], witnesses: FitWitness[], atlas?: ContinuousAtlas, fineSteps = 6, limits?: Range) {
  const bases = tangramRowView(row).frameIndices.map(i => frameBases[i]);
  const root = angularCover(row, 1, bases, limits)[0], coarse = angularCover(row, 2, bases, limits);
  let fine: Pose[][] | undefined;
  function fineChildren() {
    const groups: Pose[][] = [[], [], [], []], poses = angularCover(row, fineSteps, bases, limits);
    if (row >= TANGRAM_UPPER_ROWS) {
      poses.forEach((p, i) => groups[2 * Number(i >= fineSteps**2/2) + Number(i % fineSteps >= fineSteps/2)].push(p));
    } else {
      let index = 0;
      for (let i = 0; i < fineSteps; i++) for (let j = 0; j < fineSteps - i; j++) {
        const assign = (offset: number) => {
          const u = (i + offset) / fineSteps, v = (j + offset) / fineSteps;
          groups[u > 0.5 ? 3 : v > 0.5 ? 2 : u + v > 0.5 ? 1 : 0].push(poses[index++]);
        };
        assign(1 / 3);
        if (i + j + 1 < fineSteps) assign(2 / 3);
      }
    }
    if (!groups.every(g => g.length === (fineSteps/2)**2)) throw Error('Incomplete angular subdivision');
    return groups;
  }
  const threshold = A2C_ALPHA_MIN * 255 - 1.05; // filtered UNORM8 rounding plus weight/Float32 tie error
  function possible(p: Pose, x: number, X: number, y: number, Y: number, k: number, K: number, details: boolean) {
    if (p.clips?.some(a => affineHigh(a.r, a.u, x, X, y, Y) < -1 - 4 * guard || affineLow(a.r, a.u, x, X, y, Y) > 1 + 4 * guard)) return false;
    const values = [255, 255, 255];
    for (const i of p.order) {
      values[i] = shiftedAlpha(fr[i], p.frames[i], x, X, y, Y, k, K, details, fineSteps >= 8);
      if (p.weights.some(w => w[i] * values[i] >= threshold)) return true;
      if (!p.weights.some(w => w[0]*values[0] + w[1]*values[1] + w[2]*values[2] >= threshold)) return false;
    }
    return true;
  }
  // Raster columns are only an inexpensive initial enclosure. Every part of
  // its complement is either disproved continuously or added to the enclosure.
  const unit = 1024, band = 4, length = 1536 / band, origin = -256;
  const left = new Int16Array(length).fill(2048), right = new Int16Array(length).fill(-2048);
  const bandOf = (y: number) => Math.floor((y - origin) / band);
  for (const w of witnesses) {
    const j = bandOf(w.y * unit), x = w.x * unit;
    left[j] = Math.min(left[j], Math.floor(x)); right[j] = Math.max(right[j], Math.ceil(x));
  }
  // Warm-start each strip with actual samples from the tier extremes.
  // The exterior still undergoes the same continuous rejection test.
  if (atlas && row < TANGRAM_UPPER_ROWS) {
    const view = tangramRowView(row);
    for (const [u,v] of view.vertices) for (const k of root.eye) {
      const dir = octUVToDir(u/CUTOUT_CELLS,v/CUTOUT_CELLS);
      for (const w of physicalSamples(row,dir,k*radiusInCard,atlas.albedoBytes,atlas.normalDepthBytes,96)) {
        const x = w.x*unit, y = w.y*unit;
        for (let j = bandOf(y-2); j <= bandOf(y+2); j++) {
          left[j] = Math.min(left[j],Math.floor(x));
          right[j] = Math.max(right[j],Math.ceil(x));
        }
      }
    }
  }
  const witnessLeft = left.slice(), witnessRight = right.slice();
  function needs(x: number, y: number, n: number, fromLeft: boolean) {
    for (let j = bandOf(y); j <= bandOf(y + n - 1); j++) if (fromLeft ? x < left[j] : x + n > right[j]) return true;
    return false;
  }
  function retain(x: number, y: number, n: number, fromLeft: boolean) {
    for (let j = bandOf(y); j <= bandOf(y + n - 1); j++) {
      if (fromLeft) left[j] = Math.min(left[j], x); else right[j] = Math.max(right[j], x + n);
    }
  }
  function refine(p: Pose, k: number, K: number, x: number, y: number, n: number, fromLeft: boolean) {
    if (!needs(x, y, n, fromLeft)) return;
    const a = 2 * x / unit - 1, b = 2 * (x + n) / unit - 1, c = 2 * y / unit - 1, d = 2 * (y + n) / unit - 1;
    if (!possible(p, a, b, c, d, k, K, true)) return;
    if (n <= 2) {
      for (let j = 0; j < fineSteps; j++) if (possible(p, a, b, c, d, k + (K - k) * j / fineSteps, k + (K - k) * (j + 1) / fineSteps, true)) {
        retain(x, y, n, fromLeft); break;
      }
    } else {
      const h = n / 2, first = fromLeft ? x : x + h, second = fromLeft ? x + h : x;
      refine(p, k, K, first, y, h, fromLeft); refine(p, k, K, first, y + h, h, fromLeft);
      refine(p, k, K, second, y, h, fromLeft); refine(p, k, K, second, y + h, h, fromLeft);
    }
  }
  function visit(x: number, y: number, n: number, candidates: number, fromLeft: boolean) {
    const j0 = bandOf(y), j1 = bandOf(y + n - 1);
    let inside = true, close = true;
    for (let j = j0; j <= j1; j++) {
      if (fromLeft ? x < left[j] : x + n > right[j]) inside = false;
      if (x < witnessLeft[j] - 2 || x + n > witnessRight[j] + 2) close = false;
    }
    if (inside) return;
    const a = 2 * x / unit - 1, b = 2 * (x + n) / unit - 1, c = 2 * y / unit - 1, d = 2 * (y + n) / unit - 1;
    if (n > 16 && !possible(root, a, b, c, d, root.eye[0], root.eye[1], false)) return;
    if (n <= 32) {
      let surviving = 0;
      for (let q = 0; q < 8; q++) {
        if (!(candidates & (1 << q))) continue;
        const p = coarse[q >> 1], [k, K] = p.eye, mid = (k + K) / 2;
        const from = q & 1 ? mid : k, to = q & 1 ? K : mid;
        if (!possible(p, a, b, c, d, from, to, n <= 8)) continue;
        if (n <= 8 && !close) {
          fine ??= fineChildren();
          for (const child of fine[q >> 1]) {
            if (!needs(x, y, n, fromLeft)) return;
            refine(child, from, to, x, y, n, fromLeft);
          }
          continue;
        }
        surviving |= 1 << q;
        // Already retaining this entire box; no other pose can enlarge it.
        if (n === 1 || (close && n <= 4)) break;
      }
      candidates = surviving;
      if (!candidates) return;
    }
    if (n === 1 || (close && n <= 4)) {
      for (let j = j0; j <= j1; j++) { if (fromLeft) left[j] = Math.min(left[j], x); else right[j] = Math.max(right[j], x + n); }
      return;
    }
    const h = n / 2;
    const first = fromLeft ? x : x + h, second = fromLeft ? x + h : x;
    visit(first, y, h, candidates, fromLeft); visit(first, y + h, h, candidates, fromLeft);
    visit(second, y, h, candidates, fromLeft); visit(second, y + h, h, candidates, fromLeft);
  }
  // The upright card occupies [0,1]^2. All rotations at the pole fit in
  // [-.25,1.25]^2. The domain endpoints also bound the float raster tolerance
  // through the subsequent 1/1024 expansion.
  for (const fromLeft of [true, false]) {
    if (isHemiBasisTangramRow(row)) {
      for (let y = origin; y < 1280; y += 512) for (let i = 0; i < 3; i++) visit(origin + (fromLeft ? i : 2 - i) * 512, y, 512, 255, fromLeft);
    } else visit(0, 0, 1024, 255, fromLeft);
  }
  const boxes: ClosedBox[] = [];
  for (let j = 0; j < length;) {
    const start = j++;
    while (j < length && left[j] === left[start] && right[j] === right[start]) j++;
    if (left[start] <= right[start]) boxes.push({
      x0: (left[start] - 1) / unit, x1: (right[start] + 1) / unit,
      y0: (origin + start * band - 1) / unit, y1: (origin + j * band + 1) / unit
    });
  }
  return boxes;
}

export const lockedViews = (nearSplitR?: number) => [5, 12, 22, 34, 48, 62, 74, 85].flatMap((el, i) => Array.from({ length: 8 }, (_, j) => {
  const a = (j * 45 + 13.7 + 7.3 * i) * Math.PI / 180, e = el * Math.PI / 180;
  const dir: [number, number, number] = [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)];
  const distance = [2.78, 4.25, 7.35, 13][(j + i) % 4];
  return { ...selectTangramRow(dir, distance, nearSplitR), el, dir, inverse: 1 / distance };
}));

export const benchmarkViews = lockedViews();

export function auditPose(az: number, el: number, distance: number, nearSplitR?: number) {
  const dir = direction(az, el).toArray();
  return { ...selectTangramRow(dir, distance, nearSplitR), el, dir, inverse: 1 / distance };
}
export const coniferRegression = auditPose(118.3, 22, 2.4);
if (coniferRegression.rowIndex !== 1770) throw Error('Conifer regression changed rows');

export function triangleWitnessCounts(bytes: Uint8Array, view: ReturnType<typeof auditPose>,
  alpha: Uint8Array, depth: Uint8Array, size: number, nearSplitR?: number) {
  const mesh = validateTangramRowBytes(bytes, 0).row;
  if (!mesh) throw Error('Invalid audit mesh at row ' + view.rowIndex);
  const samples = physicalSamples(view.rowIndex, new THREE.Vector3(...view.dir), view.inverse, alpha, depth, size, nearSplitR);
  return mesh.triangles.map(tri => {
    const [a,b,c] = tri.map(i => mesh.vertices[i]);
    return samples.reduce((n,w) => n + Number(orientation(a,b,w.x,w.y)>0 &&
      orientation(b,c,w.x,w.y)>0 && orientation(c,a,w.x,w.y)>0), 0);
  });
}
export function auditTriangleWitnesses(species: SpeciesId, bytes: Uint8Array, alpha: Uint8Array, depth: Uint8Array, nearSplitR?: number) {
  const views = lockedViews(nearSplitR);
  const audit = (view: ReturnType<typeof auditPose>, size: number) => {
    const counts = triangleWitnessCounts(bytes.subarray(view.rowIndex*20,(view.rowIndex+1)*20),view,alpha,depth,size,nearSplitR);
    if (counts.some(n => !n)) throw Error(species+' sky-only triangle at row '+view.rowIndex+': '+counts.join(','));
    return counts;
  };
  const locked = views.map(v => audit(v,256));
  const regression = species === 'conifer' ? audit(coniferRegression,1024) : undefined;
  const side=auditPose(35,18,3.65,nearSplitR);
  const samples=physicalSamples(side.rowIndex,new THREE.Vector3(...side.dir),side.inverse,alpha,depth,1024,nearSplitR);
  const sideOpaqueMaxY=samples.reduce((m,p)=>Math.max(m,p.y),-Infinity);
  if (!Number.isFinite(sideOpaqueMaxY)) throw Error('Empty side-view replay for '+species);
  return { lockedViews: locked.length, minimumLockedPixels: Math.min(...locked.flat()), skyOnly:0, regression, sideOpaqueMaxY };
}

function coversSample(triangles: Point[][], x: number, y: number) {
  // Both triangles must agree on the side of a nearly collinear shared edge.
  return triangles.some(t => t.every((p, i) => orientation(p, t[(i + 1) % 3], x, y) >= 0));
}

export function replayFrozen(bytes: Uint8Array, alpha: Uint8Array, depth: Uint8Array, clippedControl = false, inverse = frozenInverse) {
  const mesh = validateTangramRowBytes(bytes, 0).row;
  if (!mesh || selectTangramRow(frozenDirection.toArray(), 1 / frozenInverse).rowIndex !== 2394) throw Error('Frozen row/mesh mismatch');
  const samples = physicalSamples(2394, frozenDirection, inverse, alpha, depth, 256);
  const triangles = mesh.triangles.map(tri => tri.map(i => mesh.vertices[i]));
  const misses = samples.filter(w => !coversSample(triangles, w.x + (clippedControl ? 0.5 : 0), w.y)).length;
  if (!samples.length || misses) throw Error('Frozen row 2394: ' + misses + ' of ' + samples.length + ' missed');
  return samples.length;
}

export function continuousWorker(atlas: ContinuousAtlas, species: SpeciesId, nearSplitR?: number, previous?: Uint8Array) {
  const cache = warpCache();
  const frames: ProofFrame[] = [];
  function bake(index: number) {
    // All upper tiers use the same angular cells. Narrow only their distance interval.
    const appended = index >= TANGRAM_TOTAL_ROWS;
    const row = appended ? index - TANGRAM_TOTAL_ROWS + TANGRAM_UPPER_ROWS_PER_TIER : index;
    const limits: Range | undefined = nearSplitR !== undefined && row >= TANGRAM_UPPER_ROWS_PER_TIER && row < TANGRAM_UPPER_ROWS
      ? (appended ? [CUTOUT_NEAR, nearSplitR] : [nearSplitR, CUTOUT_FAR]) : undefined;
    const { dir, inverse } = representative(row, limits);
    if (selectTangramRow(dir.toArray(), 1 / inverse, nearSplitR).rowIndex !== index) throw Error('Wrong representative for row ' + row);
    const start = performance.now(), witnessSize = 96;
    const witnesses = physicalSamples(row, dir, inverse, atlas.albedoBytes, atlas.normalDepthBytes, witnessSize);
    const fr = tangramRowView(row).frameIndices.map(i => frames[i] ??= proofFrame(atlas, i, cache));
    const boxes = continuousSupport(row, fr, witnesses, atlas, species === 'windswept' ? 4 : 8, limits);
    const fitStart = performance.now(), proofMs = fitStart - start;
    const uprightCard = !isHemiBasisTangramRow(index, nearSplitR);
    const seedRow = previous && index*20 >= previous.length ? row : index;
    const incumbent = previous && validateTangramRowBytes(previous,seedRow).row?.valid ?
      previous.subarray(seedRow*20,seedRow*20+20) : undefined;
    const options = { speciesHint: species, uprightCard, incumbent, minAngleDeg: 18,
      smallerTriTolerance: species === 'windswept' ? (dir.y > 0.97 ? 0.008 : 0.003) : (dir.y > 0.97 ? 0.015 : 0.006) };
    const near = row < TANGRAM_UPPER_ROWS ? row >= TANGRAM_UPPER_ROWS_PER_TIER : tangramHorizonRowSegment(row).near;
    const [minR,maxR] = limits ?? (near ? [CUTOUT_NEAR,CUTOUT_FAR] : [CUTOUT_FAR,Infinity]);
    const view = tangramRowView(row);
    const directions = row < TANGRAM_UPPER_ROWS
      ? view.vertices.map(([u,v]) => octUVToDir(u/CUTOUT_CELLS,v/CUTOUT_CELLS).lerp(dir,0.12).normalize())
      : [dir];
    const otherPoses = directions.flatMap(d => [0.07,0.93].map(t => {
      const inv = t/minR + (1-t)/maxR;
      if (selectTangramRow(d.toArray(),1/inv,nearSplitR).rowIndex!==index) throw Error('Witness outside row '+index);
      const set=physicalSamples(row,d,inv,atlas.albedoBytes,atlas.normalDepthBytes,64);
      if (!set.length) throw Error('Empty pose at row '+index);
      return set;
    }));
    if (species === 'conifer' && index === coniferRegression.rowIndex)
      otherPoses.push(physicalSamples(row,new THREE.Vector3(...coniferRegression.dir),coniferRegression.inverse,
        atlas.albedoBytes,atlas.normalDepthBytes,witnessSize));
    let fit = fitAdaptive(boxes, witnesses, options);
    if (fit.valid && otherPoses.some(set => fit.triangles.some(face => {
      const [a,b,c] = face.map(i => fit.vertices[i]);
      return !set.some(w => cross(a,b,[w.x,w.y])>0 && cross(b,c,[w.x,w.y])>0 && cross(c,a,[w.x,w.y])>0);
    }))) fit = fitAdaptive(boxes,witnesses,{...options,witnessPoses:otherPoses});
    const fitMs = performance.now() - fitStart;
    const mesh = validateTangramRowBytes(fit.bytes, 0).row;
    if (!mesh || !fit.valid || mesh.minAngleDeg < 18 || fit.emptyTriangleCount) throw Error(species + ' invalid fit at row ' + row + ' empty=' + fit.emptyTriangleCount);
    if (mesh.triangles.some((face, i) => face.some((v, j) => v !== fit.triangles[i][j])) ||
      mesh.vertices.some(([x, y], i) => x !== fit.vertices[i][0] || y !== fit.vertices[i][1])) throw Error('S1/S2 decode disagreement at row ' + row);
    const audit = verifyExactBoxUnionCoverage(mesh.vertices, mesh.triangles, boxes);
    if (!audit.covered || audit.minClearanceUv <= 0) throw Error('Uncovered box at row ' + row);
    let guardAngle = 90, aspect = 0, slope = 0;
    for (let bin = 0; bin <= 384; bin++) for (let i = 0; i < mesh.triCount; i++) {
      const tri = decodeGuardedTriangle(mesh, i, bin)!;
      const m = triangleMetrics(tri), angle = triangleMinAngleDeg(tri);
      if (!(m.twiceArea > 0 && angle >= 18)) throw Error('Invalid guarded triangle at row ' + row);
      aspect = Math.max(aspect, m.aspect); guardAngle = Math.min(guardAngle, angle);
    }
    for (let j = 0; j < mesh.boundary.length; j++) {
      const a = mesh.vertices[mesh.boundary[j]], b = mesh.vertices[mesh.boundary[(j + 1) % mesh.boundary.length]];
      if (a[1] !== b[1]) slope = Math.max(slope, Math.abs((b[0] - a[0]) / (b[1] - a[1])));
    }
    const triPoints = mesh.triangles.map(tri => tri.map(i => mesh.vertices[i]));
    if (witnesses.some(w => !coversSample(triPoints, w.x, w.y))) throw Error('Uncovered representative pixel at row ' + row);
    let frozenPixels = 0;
    if (species === 'broadleaf' && index === selectTangramRow(frozenDirection.toArray(), 1 / frozenInverse, nearSplitR).rowIndex) {
      frozenPixels = replayFrozen(fit.bytes, atlas.albedoBytes, atlas.normalDepthBytes);
    }
    if (species === 'conifer' && index === coniferRegression.rowIndex &&
        triangleWitnessCounts(fit.bytes,coniferRegression,atlas.albedoBytes,atlas.normalDepthBytes,1024).some(n=>!n))
      throw Error('Conifer row 1770 has a sky-only triangle');
    return {
      row: index, certifiedMaxY: Math.max(...boxes.map(b => b.y1)), bytes: fit.bytes, triCount: mesh.triCount, area: mesh.nominalArea, support: fit.supportArea,
      witness: witnesses.length / witnessSize ** 2, opaque: witnesses.length, angle: mesh.minAngleDeg, guardAngle, aspect, slope,
      clearance: audit.minClearanceUv, frozenPixels, proofMs, fitMs, ms: performance.now() - start
    };
  }
  return { bake };
}


export { encodeFineAtlasCertificate, decodeFineAtlasCertificate, validateLiveFineAtlasCertificate, decodeTangramTriangles } from '../src/core/cutout-layout';
export { tangramRowCount, BROADLEAF_NEAR_SPLIT_R, TANGRAM_TOTAL_ROWS, LEGACY_TOTAL_ROWS, LEGACY_LUT_WIDTH } from '../src/core/types';
export { legacyCutoutRowForTangram } from '../src/core/octahedral';


/** Compare the four methods on identical, physical Card2 sample centers. */
export function auditLockedViews(species: SpeciesId, atlas: ReturnType<typeof cpuBakeAtlases>,
  tangram: Uint8Array, legacy: Uint8Array, v2?: Uint8Array, nearSplitR?: number) {
  const size = 256;
  const coverage = {
    testedViews: 0, totalOpaqueReferencePx: 0, tangram6CutoffPx: 0, tangramFar1CutoffPx: 0,
    star16CutoffPx: 0, strips16CutoffPx: 0
  };
  const rows = lockedViews(nearSplitR);
  if (species === 'broadleaf') rows.push({
    ...selectTangramRow(frozenDirection.toArray(), 1 / frozenInverse, nearSplitR),
    dir: frozenDirection.toArray(), inverse: frozenInverse, el: NaN
  });
  let v2Empty = 0, v3Empty = 0;
  for (const view of rows) {
    const dir = new THREE.Vector3(...view.dir), upright = uprightCardBasis(dir);
    const pole = isHemiBasisTangramRow(view.rowIndex, nearSplitR), card = pole ? hemiOctaBasis(dir) : upright;
    const mesh = validateTangramRowBytes(tangram, view.rowIndex).row;
    if (!mesh) throw Error('Invalid audit row ' + view.rowIndex);
    const shapes = decodeLegacyShapes(legacy.subarray(44 * view.legacyRowIndex), pole);
    const tris = mesh.triangles.map(tri => tri.map(i => mesh.vertices[i]));
    const hit = (polys: Polygon[], w: FitWitness) => polys.some(t => t.every((p, i) => cross(p, t[(i + 1) % t.length], [w.x, w.y]) >= -1e-12));
    const samples = physicalSamples(view.rowIndex, dir, view.inverse, atlas.albedoBytes, atlas.normalDepthBytes, size, nearSplitR);
    coverage.testedViews++; coverage.totalOpaqueReferencePx += samples.length;
    for (const w of samples) {
      coverage.tangram6CutoffPx += Number(!hit(tris, w));
      coverage.tangramFar1CutoffPx += Number(!hit(shapes.far1, w));
      coverage.star16CutoffPx += Number(!hit(shapes.star, w));
      coverage.strips16CutoffPx += Number(!hit(shapes.strips, w));
    }
    if (v2 && Number.isFinite(view.el)) {
      const old = decodeTangramTriangles(v2.subarray(view.legacyRowIndex * 60));
      const seam = mesh.triangles.map((_, i) => decodeGuardedTriangle(mesh, i, 1)!);
      const xx = card.right.dot(upright.right), xy = card.right.dot(upright.up), yx = card.up.dot(upright.right), yy = card.up.dot(upright.up);
      for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
        const x = (i + 0.5) / size - 0.5, y = (j + 0.5) / size - 0.5;
        const w = { x: 0.5 + xx * x + xy * y, y: 0.5 + yx * x + yy * y };
        v3Empty += Number(hit(seam, w)); v2Empty += Number(hit(old, w));
      }
      v2Empty -= samples.reduce((n, w) => n + Number(hit(old, w)), 0);
      v3Empty -= samples.reduce((n, w) => n + Number(hit(seam, w)), 0);
    }
  }
  if (coverage.tangram6CutoffPx || coverage.tangramFar1CutoffPx || coverage.star16CutoffPx || coverage.strips16CutoffPx)
    throw Error(species + ' locked-view audit: ' + JSON.stringify(coverage));
  return { coverage, seamGuardEmptyReduction: v2 ? 1 - v3Empty / v2Empty : null };
}


export function nominalV2Area(bytes: Uint8Array, row: number) {
  const offset = row * CUTOUT_LUT_WIDTH * 4;
  let area = 0;
  for (let i = 0; i < 3; i++) {
    const p = offset + 4 * (i + 1), height = bytes[offset + i + 1] - bytes[offset + i];
    area += 0.5 * height * (bytes[p + 1] - bytes[p] + bytes[p + 3] - bytes[p + 2]) * BAND_SCALE ** 2;
  }
  return area;
}
