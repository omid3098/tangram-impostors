import { Vector3 } from 'three';
import { decodeLegacyLut } from '../src/core/cutouts';
import { CARD_SHAPE, decodeGuardedTriangle, decodeLegacyShapes, decodeShapes, decodeTangramRow, effectiveTangram, FALLBACK_SHAPES } from '../src/core/cutout-layout';
import {
  geometryCardBasisForRow, hemiOctaBasis, horizonRowSegment, isHemiBasisRow, isHemiBasisTangramRow, octUVToDir,
  selectCutoutRow, selectTangramRow, selectViewTriangle, tangramHorizonRowSegment, uprightCardBasis,
} from '../src/core/octahedral';
import {
  A2C_ALPHA_MIN, ALPHA_CUTOFF, ATLAS_CELLS, ATLAS_SIZE, CUTOUT_CELLS, CUTOUT_FALLBACK, CUTOUT_FAR,
  CUTOUT_HORIZON_TIER_ROWS, CUTOUT_LUT_WIDTH, CUTOUT_MIN_SIN, CUTOUT_NEAR, CUTOUT_SUBDIV, CUTOUT_UPPER_ROWS, LEGACY_LUT_WIDTH, LEGACY_TOTAL_ROWS,
  MAX_PARALLAX_SHIFT, TANGRAM_BYTES_PER_ROW, TANGRAM_HORIZON_ROWS_PER_TIER, TANGRAM_TOTAL_ROWS,
  TANGRAM_UPPER_ROWS, TILE_GUTTER, TILE_SIZE, tangramRowCount, type BakedSpeciesCutouts, type CutoutPoint, type CutoutPolygon, type SpeciesId,
} from '../src/core/types';

export const frozenPose = {
  dir: [0.42214978036841666, 0.7328310297614472, 0.5336180701153911] as const,
  invDist: 0.3285331926342575,
  row: 2394,
};

export function direction(azimuth: number, elevation: number) {
  const a = azimuth * Math.PI / 180, b = elevation * Math.PI / 180;
  return new Vector3(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b));
}

export const modes = [
  { blend: true, parallax: true }, { blend: false, parallax: true },
  { blend: true, parallax: false }, { blend: false, parallax: false },
] as const;

const size = TILE_SIZE;
const cardRadius = (1 - 2 * TILE_GUTTER / TILE_SIZE) / 1.03;
const sampleCoord = (a: number) => Math.min(TILE_SIZE - TILE_GUTTER, Math.max(TILE_GUTTER, a * TILE_SIZE)) - 0.5;
const methods = ['far1', 'star', 'strips'] as const;

function atlasTiles(albedo: Uint8Array, depth: Uint8Array) {
  if (albedo.length !== ATLAS_SIZE ** 2 * 4 || depth.length !== albedo.length) throw Error('Expected two RGBA atlases');
  const n = ATLAS_SIZE / TILE_SIZE;
  return Array.from({ length: n * n }, (_, frame) => {
    const alpha = new Uint8Array(TILE_SIZE ** 2), z = new Uint8Array(TILE_SIZE ** 2);
    for (let y = 0, i = 0; y < TILE_SIZE; y++) {
      let p = ((Math.floor(frame / n) * TILE_SIZE + y) * ATLAS_SIZE + (frame % n) * TILE_SIZE) * 4 + 3;
      for (let x = 0; x < TILE_SIZE; x++, i++, p += 4) {
        alpha[i] = albedo[p];
        z[i] = depth[p];
      }
    }
    return { alpha, z };
  });
}

function sample(tile: Uint8Array, u: number, v: number) {
  const x = sampleCoord(u), y = sampleCoord(v), ix = Math.floor(x), iy = Math.floor(y);
  const a = x - ix, b = y - iy, i = iy * TILE_SIZE + ix, j = i + TILE_SIZE;
  return ((1 - a) * tile[i] + a * tile[i + 1]) * (1 - b) + ((1 - a) * tile[j] + a * tile[j + 1]) * b;
}

function rasterize(polygons: CutoutPolygon[]) {
  const mask = new Uint8Array(size * size);
  for (const poly of polygons) for (let row = 0; row < size; row++) {
    let left = 0, right = 1;
    const y = (row + 0.5) / size;
    for (let i = 0; i < poly.length; i++) {
      const [a, b] = poly[i], [c, d] = poly[(i + 1) % poly.length];
      // Intersect this scanline with every CCW half-plane.
      const numerator = (c - a) * (y - b) + 1e-12;
      if (d > b) right = Math.min(right, a + numerator / (d - b));
      else if (d < b) left = Math.max(left, a + numerator / (d - b));
      else if (numerator < 0) { right = -1; break; }
    }
    const first = Math.max(0, Math.ceil(left * size - 0.5)), last = Math.min(size - 1, Math.floor(right * size - 0.5));
    if (first <= last) mask.fill(1, row * size + first, row * size + last + 1);
  }
  return mask;
}

function poses(quick: boolean, species: SpeciesId, legacy = false, nearSplitR?: number) {
  const result = [];
  if (species === 'broadleaf') result.push({ name: 'frozen row 2394', dir: new Vector3(...frozenPose.dir), distance: 1 / frozenPose.invDist });
  for (const [name, dir, distance] of [
    ['pole', direction(0, 90), 3], ['horizon', direction(15, 0), 4],
    ['atlas texel centers', direction(0, 0), Infinity],
    ['lower horizon', direction(15, -11.75), 2.35], ['saturated shift', direction(33, 2), 0.3],
    ['near grazing', direction(137, -11.75), 2.35], ['texel/view boundary', octUVToDir(17 / 28, 12 / 28), 4],
  ] as const) result.push({ name, dir, distance });
  for (const seam of [CUTOUT_NEAR, ...(nearSplitR ? [nearSplitR] : []), CUTOUT_FAR]) for (const delta of [-1e-6, 0, 1e-6]) {
    result.push({ name: 'distance seam', dir: direction(35, 18), distance: seam + delta });
  }
  if (quick) return result;
  for (const elevation of [1, 8, 24, 45, 70, 85, 89.99]) {
    for (const azimuth of [11, 87, 173, 263, 337]) for (const distance of [2.35, 4, 7.35, 50, Infinity]) {
      result.push({ name: 'upper grid', dir: direction(azimuth + elevation * 0.9, elevation), distance });
    }
  }
  for (let i = 0; i < (legacy ? CUTOUT_HORIZON_TIER_ROWS : TANGRAM_HORIZON_ROWS_PER_TIER); i++) {
    const { start, end } = legacy ? horizonRowSegment(CUTOUT_UPPER_ROWS + i)
      : tangramHorizonRowSegment(TANGRAM_UPPER_ROWS + i);
    for (const [t, sin] of [[0, CUTOUT_MIN_SIN + 1e-4], [0.5, -0.12], [1, -0.000001]]) {
      const { x: u, y: v } = start.clone().lerp(end, t);
      const dir = new Vector3(u - v, 0, u + v - 1).normalize().multiplyScalar(Math.sqrt(1 - sin ** 2)).setY(sin);
      for (const distance of [2.35, 5.99, 6, 8, Infinity]) result.push({ name: 'horizon grid', dir, distance });
    }
  }
  return result;
}

type Tiles = ReturnType<typeof atlasTiles>;

function frameCoverage(dir: Vector3, distance: number, tiles: Tiles, subdiv: 2 | 4) {
  const view = selectViewTriangle(dir, subdiv);
  const forward = dir.clone().setY(Math.max(0, dir.y)).normalize();
  const upright = uprightCardBasis(forward);
  const length = dir.length();
  const inverse = Number.isFinite(distance) ? 1 / (distance * cardRadius) : 0;
  const dominant = view.weights.indexOf(Math.max(...view.weights));
  const project = (v: Vector3) => [v.dot(upright.right), v.dot(upright.up), v.dot(dir) / length];
  const frames = view.frameCoords.map(([x, y], i) => {
    const { forward, right, up } = hemiOctaBasis(octUVToDir(x / ATLAS_CELLS, y / ATLAS_CELLS));
    return { tile: tiles[view.frameIndices[i]], weight: view.weights[i], nearest: i === dominant,
      f: project(forward), r: project(right), u: project(up) };
  });
  const shiftedBlend = new Float64Array(size * size), blend = new Float64Array(size * size);
  const shiftedNearest = new Float64Array(size * size), nearest = new Float64Array(size * size);
  let saturatedSamples = 0;
  const clampShift = (x: number) => Math.max(-MAX_PARALLAX_SHIFT, Math.min(MAX_PARALLAX_SHIFT, x));
  for (const { tile, weight, nearest: isNearest, f, r, u } of frames) {
    if (weight <= 0) continue;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const px = 2 * (x + 0.5) / size - 1, py = 2 * (y + 0.5) / size - 1;
      const h = px * f[0] + py * f[1], w = px * r[0] + py * r[1], t = px * u[0] + py * u[1];
      const factor = 0.5 / Math.max(f[2] - h * inverse, 0.15 * inverse);
      const dx = (r[2] - w * inverse) * factor, dy = (u[2] - t * inverse) * factor;
      const s0 = 0.5 + 0.5 * w - dx * h, t0 = 0.5 + 0.5 * t - dy * h;
      if (!(s0 >= 0 && s0 <= 1 && t0 >= 0 && t0 <= 1)) continue;
      const plain = sample(tile.alpha, s0, t0);
      const z = 2 * sample(tile.z, s0, t0) / 255 - 1;
      const sx = dx * z, sy = dy * z;
      if (Math.abs(sx) >= MAX_PARALLAX_SHIFT || Math.abs(sy) >= MAX_PARALLAX_SHIFT) saturatedSamples++;
      const s1 = s0 + clampShift(sx), t1 = t0 + clampShift(sy);
      const shifted = s1 >= 0 && s1 <= 1 && t1 >= 0 && t1 <= 1 ? sample(tile.alpha, s1, t1) : 0;
      const i = y * size + x;
      blend[i] += weight * plain;
      shiftedBlend[i] += weight * shifted;
      if (isNearest) { nearest[i] = plain; shiftedNearest[i] = shifted; }
    }
  }
  return { view, forward, upright, saturatedSamples, coverage: [shiftedBlend, shiftedNearest, blend, nearest] };
}

export async function denseTangramHoldout(species: SpeciesId, albedo: Uint8Array, depth: Uint8Array, { quick = false, injectClip = false }, baked: BakedSpeciesCutouts) {
  const rowCount = tangramRowCount(baked.nearSplitR);
  const decode = (base64: string) => Uint8Array.from(atob(base64), c => c.charCodeAt(0));
  const tangramBytes = decode(baked.tangramV3Base64 ?? ''), legacyBytes = await decodeLegacyLut(baked);
  const legacyStride = legacyBytes.length / LEGACY_TOTAL_ROWS;
  if (tangramBytes.length !== rowCount * TANGRAM_BYTES_PER_ROW
    || ![LEGACY_LUT_WIDTH * 4, CUTOUT_LUT_WIDTH * 4].includes(legacyStride)) throw Error('Unexpected holdout LUT size');
  const tiles = atlasTiles(albedo, depth);
  const counts = { species, testedViews: 0, certifiedViews: 0, modeFallbackViews: 0, domainFallbackViews: 0,
    frozenOpaque: 0, saturatedSamples: 0, certifiedSaturatedSamples: 0, totalOpaqueReferencePx: 0,
    tangram6CutoffPx: 0, card2CutoffPx: 0, tangramFar1CutoffPx: 0, star16CutoffPx: 0, strips16CutoffPx: 0 };
  const fullCard = rasterize(CARD_SHAPE);
  const examples = [];
  for (const { name, dir, distance } of poses(quick, species, false, baked.nearSplitR)) {
    const { rowIndex } = selectTangramRow(dir.toArray(), distance, baked.nearSplitR);
    const inDomain = rowIndex < rowCount;
    const row = decodeTangramRow(tangramBytes, inDomain ? rowIndex : 0);
    const v3 = frameCoverage(dir, distance, tiles, CUTOUT_SUBDIV);
    const legacyView = selectViewTriangle(dir);
    const sameReference = legacyView.frameIndices.every((tile, i) => tile === v3.view.frameIndices[i]
      && legacyView.weights[i] === v3.view.weights[i]);
    const old = sameReference ? v3 : frameCoverage(dir, distance, tiles, 2);
    counts.saturatedSamples += v3.saturatedSamples;
    const project = (shapes: CutoutPolygon[], basis: ReturnType<typeof uprightCardBasis>) =>
      shapes.map(poly => poly.map(([u, v]): CutoutPoint => [
        0.5 + (u - 0.5) * basis.right.dot(v3.upright.right) + (v - 0.5) * basis.up.dot(v3.upright.right),
        0.5 + (u - 0.5) * basis.right.dot(v3.upright.up) + (v - 0.5) * basis.up.dot(v3.upright.up),
      ]));
    const legacyRow = selectCutoutRow(legacyView, dir, distance);
    const legacy = legacyBytes.subarray(legacyRow * legacyStride, (legacyRow + 1) * legacyStride);
    const legacyPole = isHemiBasisRow(legacyRow);
    const decodeLegacy = legacyStride === LEGACY_LUT_WIDTH * 4 ? decodeLegacyShapes : decodeShapes;
    const shapes = legacyRow === CUTOUT_FALLBACK ? FALLBACK_SHAPES : decodeLegacy(legacy, legacyPole);
    const legacyMasks = methods.map(method => rasterize(
      legacyPole ? project(shapes[method], geometryCardBasisForRow(legacyRow, old.forward)) : shapes[method]));
    if (name === 'frozen row 2394' && rowIndex !== (baked.nearSplitR && distance < baked.nearSplitR ? 4186 : frozenPose.row)) throw Error(`Frozen row changed to ${rowIndex}`);
    const before = counts.tangram6CutoffPx;
    for (const [index, mode] of modes.entries()) {
      const state = effectiveTangram(row, rowIndex, { ...mode, validAsset: true, inDomain, rowCount, cardGuard: 0 });
      const expectedFallback = index !== 0 || !inDomain;
      if (state.useCardFallback !== expectedFallback) throw Error(`${species} ${name} row ${rowIndex}: ${state.reason}`);
      let mask = fullCard;
      if (!state.useCardFallback) {
        counts.certifiedViews++;
        counts.certifiedSaturatedSamples += v3.saturatedSamples;
        let triangles: CutoutPolygon[] = Array.from({ length: state.activeTriangles }, (_, i) => decodeGuardedTriangle(row, i, 1)!);
        if (injectClip && name === 'frozen row 2394') triangles = triangles.map(tri => tri.map(([u, v]) => [u + 1, v]));
        if (isHemiBasisTangramRow(rowIndex, baked.nearSplitR)) triangles = project(triangles, hemiOctaBasis(v3.forward));
        mask = rasterize(triangles);
      } else if (index !== 0) counts.modeFallbackViews++;
      else counts.domainFallbackViews++;
      const threshold = (mode.blend ? A2C_ALPHA_MIN : ALPHA_CUTOFF) * 255;
      const coverage = v3.coverage[index], legacyCoverage = old.coverage[index];
      const comparison = ['tangramFar1CutoffPx', 'star16CutoffPx', 'strips16CutoffPx'] as const;
      for (let i = 0; i < coverage.length; i++) {
        const hits = Number(coverage[i] >= threshold) + Number(mode.blend && coverage[i] >= ALPHA_CUTOFF * 255);
        if (hits) {
          counts.totalOpaqueReferencePx += hits;
          if (index === 0 && name === 'frozen row 2394') counts.frozenOpaque += hits;
          if (!mask[i]) counts[state.useCardFallback ? 'card2CutoffPx' : 'tangram6CutoffPx'] += hits;
        }
        const legacyHits = Number(legacyCoverage[i] >= threshold) + Number(mode.blend && legacyCoverage[i] >= ALPHA_CUTOFF * 255);
        if (legacyHits) for (const [j, key] of comparison.entries()) if (!legacyMasks[j][i]) counts[key] += legacyHits;
      }
      counts.testedViews += mode.blend ? 2 : 1;
    }
    if (before !== counts.tangram6CutoffPx && examples.length < 15) examples.push({ name, rowIndex, distance, dir: dir.toArray() });
  }
  if ((species === 'broadleaf' && counts.frozenOpaque === 0) || counts.saturatedSamples === 0) {
    throw Error('Holdout fixtures exercised no reference samples');
  }
  if (injectClip && counts.tangram6CutoffPx === 0) throw Error('The clipped control exercised no Tangram miss');
  if ([counts.tangram6CutoffPx, counts.card2CutoffPx, counts.tangramFar1CutoffPx, counts.star16CutoffPx, counts.strips16CutoffPx].some(Boolean)) {
    throw Error(`Dense holdout lost reference pixels: ${JSON.stringify({ ...counts, examples })}`);
  }
  return counts;
}

// The baker still builds legacy comparison rows in v2-format chunks. Check each
// chunk against its own geometry before the v3 verifier checks the final payload.
export function denseHoldout(bytes: Uint8Array, albedo: Uint8Array, depth: Uint8Array, slot = 0, stride = 1) {
  const tiles = atlasTiles(albedo, depth);
  const counts = { testedViews: 0, totalOpaqueReferencePx: 0, tangram6CutoffPx: 0,
    tangramFar1CutoffPx: 0, star16CutoffPx: 0, strips16CutoffPx: 0 };
  const names = ['tangram', ...methods] as const;
  const keys = ['tangram6CutoffPx', 'tangramFar1CutoffPx', 'star16CutoffPx', 'strips16CutoffPx'] as const;
  const width = CUTOUT_LUT_WIDTH * 4;
  for (const { dir, distance } of poses(false, 'conifer', true)) {
    const row = selectCutoutRow(selectViewTriangle(dir), dir, distance);
    if ((row === CUTOUT_FALLBACK ? 0 : row % stride) !== slot) continue;
    const { forward, upright, coverage } = frameCoverage(dir, distance, tiles, 2);
    const pole = isHemiBasisRow(row);
    const basis = geometryCardBasisForRow(row, forward);
    const offset = Math.floor(row / stride) * width;
    const shapes = row === CUTOUT_FALLBACK ? FALLBACK_SHAPES : decodeShapes(bytes.subarray(offset, offset + width), pole);
    const masks = names.map(method => rasterize(pole ? shapes[method].map(poly => poly.map(([u, v]): CutoutPoint => [
      0.5 + (u - 0.5) * basis.right.dot(upright.right) + (v - 0.5) * basis.up.dot(upright.right),
      0.5 + (u - 0.5) * basis.right.dot(upright.up) + (v - 0.5) * basis.up.dot(upright.up),
    ])) : shapes[method]));
    for (const [mode, alpha] of coverage.entries()) {
      const threshold = (modes[mode].blend ? A2C_ALPHA_MIN : ALPHA_CUTOFF) * 255;
      for (let i = 0; i < alpha.length; i++) {
        const hits = Number(alpha[i] >= threshold) + Number(modes[mode].blend && alpha[i] >= ALPHA_CUTOFF * 255);
        if (!hits) continue;
        counts.totalOpaqueReferencePx += hits;
        for (const [j, key] of keys.entries()) if (!masks[j][i]) counts[key] += hits;
      }
      counts.testedViews += modes[mode].blend ? 2 : 1;
    }
  }
  if (keys.some(key => counts[key])) throw Error(`Legacy holdout lost reference pixels: ${JSON.stringify(counts)}`);
  return counts;
}
