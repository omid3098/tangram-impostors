import { Vector3 } from 'three';
import { decodeShapes, FALLBACK_SHAPES } from '../src/core/cutout-layout';
import { geometryCardBasisForRow, hemiOctaBasis, horizonRowSegment, isHemiBasisRow, octUVToDir, selectCutoutRow, selectViewTriangle, uprightCardBasis } from '../src/core/octahedral';
import {
  A2C_ALPHA_MIN, ALPHA_CUTOFF, ATLAS_CELLS, ATLAS_SIZE, CUTOUT_FALLBACK, CUTOUT_FAR, CUTOUT_HORIZON_TIER_ROWS, CUTOUT_LUT_WIDTH, CUTOUT_NEAR, CUTOUT_UPPER_ROWS, CUTOUT_VIEW_EPSILON, MAX_PARALLAX_SHIFT,
  TILE_GUTTER, TILE_SIZE, type CutoutPoint, type CutoutPolygon,
} from '../src/core/types';

const size = 256;
const cardRadius = (1 - 2 * TILE_GUTTER / TILE_SIZE) / 1.03;
const methods = ['tangram', 'far1', 'star', 'strips'] as const;
const distances = [2.35, 4, 7.35, 50, Infinity];

const sampleCoord = (a: number) => Math.min(TILE_SIZE-TILE_GUTTER, Math.max(TILE_GUTTER,a*TILE_SIZE))-0.5;
function sample(tile: Uint8Array, i: number, x: number, y: number) {
  const j = i+TILE_SIZE;
  return ((1-x)*tile[i]+x*tile[i+1])*(1-y) + ((1-x)*tile[j]+x*tile[j+1])*y;
}
function atlasTiles(albedo: Uint8Array, depth: Uint8Array) {
  const n = ATLAS_SIZE/TILE_SIZE;
  return Array.from({length: n*n}, (_,frame) => {
    const alpha = new Uint8Array(TILE_SIZE**2), z = new Uint8Array(TILE_SIZE**2);
    for (let y = 0, i = 0; y < TILE_SIZE; y++) {
      let p = ((Math.floor(frame/n)*TILE_SIZE+y)*ATLAS_SIZE + (frame%n)*TILE_SIZE)*4+3;
      for (let x = 0; x < TILE_SIZE; x++, i++, p += 4) { alpha[i] = albedo[p]; z[i] = depth[p]; }
    }
    return {alpha,z};
  });
}

function rasterize(polygons: CutoutPolygon[]) {
  const mask = new Uint8Array(size*size);
  for (const poly of polygons) for (let row = 0; row < size; row++) {
    let left = 0, right = 1;
    const y = (row+0.5)/size;
    for (let i = 0; i < poly.length; i++) {
      const [a,b] = poly[i], [c,d] = poly[(i+1) % poly.length];
      // Intersect this scanline with every CCW half-plane, including its boundary.
      const numerator = (c-a)*(y-b) + 1e-12;
      if (d > b) right = Math.min(right, a+numerator/(d-b));
      else if (d < b) left = Math.max(left, a+numerator/(d-b));
      else if (numerator < 0) { right = -1; break; }
    }
    const first = Math.ceil(left*size-0.5), last = Math.floor(right*size-0.5);
    if (first <= last) mask.fill(1,row*size+first,row*size+last+1);
  }
  return mask;
}

function direction(azimuth: number, elevation: number) {
  const a = azimuth * Math.PI / 180, b = elevation * Math.PI / 180;
  return new Vector3(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b));
}

export function denseHoldout(bytes: Uint8Array, albedo: Uint8Array, depth: Uint8Array, slot = 0, stride = 1) {
  const tiles = atlasTiles(albedo,depth);
  const directions = [direction(15, 15), direction(15, 85), direction(15, 0), direction(91, 89.99), direction(0, 90)];
  for (const elevation of [1, 8, 24, 45, 70, 85]) {
    for (const azimuth of [11, 87, 173, 263, 337]) directions.push(direction(azimuth + elevation * 0.9, elevation));
  }
  const poses = directions.flatMap(dir => distances.map(distance => ({ dir, distance })));
  for (const distance of [CUTOUT_NEAR-CUTOUT_VIEW_EPSILON,CUTOUT_NEAR,
    CUTOUT_FAR-CUTOUT_VIEW_EPSILON,CUTOUT_FAR,CUTOUT_FAR+CUTOUT_VIEW_EPSILON]) {
    for (const dir of [direction(35,18),direction(35,-5)]) poses.push({dir,distance});
  }
  for (const delta of [-0.001,0,0.001]) for (const distance of [5,7.35]) {
    poses.push({dir: new Vector3(-2,4+delta,-1).normalize(),distance});
  }
  poses.push({dir: direction(35,18),distance: 7.35},{dir: direction(35,2),distance: 5});
  for (let el = 0; el <= 5; el++) for (const distance of [5,6,7.35]) poses.push({dir: direction(0,el),distance});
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
    if ((selected === CUTOUT_FALLBACK ? 0 : selected % stride) !== slot) continue;
    const pole = isHemiBasisRow(selected);
    const forward = dir.clone().setY(Math.max(0, dir.y)).normalize();
    const { right, up } = uprightCardBasis(forward);
    const cutout = geometryCardBasisForRow(selected, forward);
    const origin = Number.isFinite(distance) ? dir.clone().multiplyScalar(distance * cardRadius) : dir;
    const inverseDist = Number.isFinite(distance) ? 1 : 0;
    const shapes = selected === CUTOUT_FALLBACK ? FALLBACK_SHAPES
      : decodeShapes(bytes.subarray(Math.floor(selected / stride) * CUTOUT_LUT_WIDTH * 4), pole);
    const masks = methods.map(method => rasterize(pole ? shapes[method].map(poly => poly.map(([x,y]): CutoutPoint => [
      0.5+(x-0.5)*cutout.right.dot(right)+(y-0.5)*cutout.up.dot(right),
      0.5+(x-0.5)*cutout.right.dot(up)+(y-0.5)*cutout.up.dot(up),
    ])) : shapes[method]));
    const dominant = view.weights.indexOf(Math.max(...view.weights));
    const frame = view.frameCoords.map(([x, y], i) => {
      const basis = hemiOctaBasis(octUVToDir(x / ATLAS_CELLS, y / ATLAS_CELLS));
      const project = (v: Vector3) => [v.dot(right), v.dot(up), v.dot(origin)];
      return { tile: tiles[view.frameIndices[i]], weight: view.weights[i], nearest: i === dominant,
        f: project(basis.forward), r: project(basis.right), u: project(basis.up) };
    }).filter(frame => frame.weight > 0);
    const apply = (shift: number) => Math.max(-MAX_PARALLAX_SHIFT, Math.min(MAX_PARALLAX_SHIFT, shift));
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size, v = (y + 0.5) / size;
      const px = 2 * u - 1, py = 2 * v - 1;
      let blend = 0, shiftedBlend = 0, nearest = 0, shiftedNearest = 0;
      for (let i = 0; i < frame.length; i++) {
        const { tile, weight, nearest: isNearest, f, r, u } = frame[i];
        const h = px * f[0] + py * f[1], w = px * r[0] + py * r[1], t = px * u[0] + py * u[1];
        const norm = 0.5 / Math.max(f[2] - h * inverseDist, 0.15);
        const dx = (r[2] - w * inverseDist) * norm, dy = (u[2] - t * inverseDist) * norm;
        const s0 = 0.5 + 0.5 * w - dx * h, t0 = 0.5 + 0.5 * t - dy * h;
        if (s0 < 0 || s0 > 1 || t0 < 0 || t0 > 1) continue;
        const ax = sampleCoord(s0), ay = sampleCoord(t0), ix = Math.floor(ax), iy = Math.floor(ay);
        const offset = iy*TILE_SIZE+ix, fx = ax-ix, fy = ay-iy;
        const plain = sample(tile.alpha,offset,fx,fy);
        const z = 2 * sample(tile.z,offset,fx,fy) / 255 - 1;
        const s1 = s0 + apply(dx * z), t1 = t0 + apply(dy * z);
        let shifted = 0;
        if (s1 >= 0 && s1 <= 1 && t1 >= 0 && t1 <= 1) {
          const x = sampleCoord(s1), y = sampleCoord(t1), ix = Math.floor(x), iy = Math.floor(y);
          shifted = sample(tile.alpha,iy*TILE_SIZE+ix,x-ix,y-iy);
        }
        blend += weight * plain;
        shiftedBlend += weight * shifted;
        if (isNearest) { nearest = plain; shiftedNearest = shifted; }
      }
      const hits = Number(blend >= A2C_ALPHA_MIN*255) + Number(shiftedBlend >= A2C_ALPHA_MIN*255)
        + Number(blend >= ALPHA_CUTOFF*255) + Number(shiftedBlend >= ALPHA_CUTOFF*255)
        + Number(nearest >= ALPHA_CUTOFF*255) + Number(shiftedNearest >= ALPHA_CUTOFF*255);
      if (!hits) continue;
      counts.totalOpaqueReferencePx += hits;
      for (let i = 0; i < methods.length; i++) {
        if (!masks[i][y*size+x]) misses[i] += hits;
      }
    }
    counts.testedViews += 6;
  }
  [counts.tangram6CutoffPx, counts.tangramFar1CutoffPx, counts.star16CutoffPx, counts.strips16CutoffPx] = misses;
  if (misses.some(Boolean)) throw Error(`Dense holdout lost reference pixels: ${JSON.stringify(counts)}`);
  return counts;
}
