import * as THREE from 'three';
import { hemiOctaBasis, octUVToDir, rasterizeAtlas } from './atlas-raster';
import { createProceduralTree } from './trees';
import {
  ATLAS_CELLS, ATLAS_GRID, ATLAS_SIZE, CUTOUT_CELLS, CUTOUT_FALLBACK, CUTOUT_FAR, CUTOUT_HORIZON_TIER_ROWS,
  CUTOUT_MIN_SIN, CUTOUT_NEAR, CUTOUT_SUBDIV, CUTOUT_TRI_COUNT, CUTOUT_UPPER_ROWS, CUTOUT_VIEW_EPSILON,
  LEGACY_CUTOUT_CELLS, TANGRAM_HORIZON_ROWS_PER_TIER, TANGRAM_TOTAL_ROWS, TANGRAM_UPPER_ROWS,
  tangramRowCount, TANGRAM_UPPER_ROWS_PER_TIER, TILE_SIZE, TILE_GUTTER,
} from './types';
import type { SpeciesId, ViewSelection } from './types';

export function dirToOctUV(dir: THREE.Vector3, out = new THREE.Vector2()): THREE.Vector2 {
  if (dir.y < 0 && (dir.x || dir.z)) {
    const edge = perimeterEdge(dir.x, dir.z);
    return perimeterUV(edge, perimeterCoordinate(edge, dir.x, dir.z), out);
  }
  const y = Math.max(0, dir.y),
    sum = Math.abs(dir.x) + y + Math.abs(dir.z);
  if (!sum) return out.set(1, 1);
  return out.set(0.5 * ((dir.x + dir.z) / sum + 1), 0.5 * ((dir.z - dir.x) / sum + 1));
}

export { bleedAtlasEdges, hemiOctaBasis, hemiOctaBasis as computeViewBasis, octUVToDir } from './atlas-raster';

export function uprightCardBasis(n: THREE.Vector3) {
  const right = new THREE.Vector3(n.z, 0, -n.x);
  if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
  else right.normalize();
  return { forward: n.clone(), right, up: new THREE.Vector3().crossVectors(n, right) };
}

function isHemiBasisVertex(u: number, v: number): boolean {
  const x = u - v;
  const z = u + v - LEGACY_CUTOUT_CELLS;
  const y = LEGACY_CUTOUT_CELLS - Math.abs(x) - Math.abs(z);
  return y >= 0 && y * y >= 3 * (x * x + z * z);
}

export function isHemiBasisSubTri(subX: number, subY: number, upper: boolean): boolean {
  return isHemiBasisVertex(subX, subY) && isHemiBasisVertex(subX + 1, subY + 1)
    && (upper ? isHemiBasisVertex(subX, subY + 1) : isHemiBasisVertex(subX + 1, subY));
}

export function isHemiBasisRow(row: number): boolean {
  if (row < 0 || row >= CUTOUT_UPPER_ROWS) return false;
  const sub = row % CUTOUT_TRI_COUNT;
  return isHemiBasisSubTri((sub >> 1) % LEGACY_CUTOUT_CELLS, Math.floor((sub >> 1) / LEGACY_CUTOUT_CELLS), (sub & 1) !== 0);
}

export function geometryCardBasisForRow(row: number, n: THREE.Vector3): ReturnType<typeof hemiOctaBasis> {
  return isHemiBasisRow(row) ? hemiOctaBasis(n) : uprightCardBasis(n);
}

export function selectViewTriangle(dir: THREE.Vector3, subdiv: 2 | 4 = 2): ViewSelection {
  let cellX: number, cellY: number, fx: number, fy: number, upperTri: boolean;
  const x = Math.fround(dir.x), z = Math.fround(dir.z);
  if (Math.fround(dir.y) < 0 && (x || z)) {
    const edge = perimeterEdge(x, z);
    const sum = Math.fround(Math.abs(x) + Math.abs(z));
    const cells = subdiv * ATLAS_CELLS;
    const scaled = Math.fround(perimeterComponent(edge, x, z) * cells);
    const seg = perimeterSegment(scaled, sum, cells);
    const cell = subdiv === CUTOUT_SUBDIV ? seg >> 2 : seg >> 1;
    const start = Math.fround(subdiv * cell * sum);
    const end = Math.fround(subdiv * (cell + 1) * sum);
    const frac = scaled === Math.fround(seg * sum) ? (seg & (subdiv - 1)) / subdiv : scaled === end ? 1
      : THREE.MathUtils.clamp(Math.fround(Math.fround(scaled - start) / (subdiv * sum)), 0, 1);
    const last = ATLAS_CELLS - 1;
    cellX = edge === 1 ? last : edge === 3 ? 0 : cell;
    cellY = edge === 0 ? 0 : edge === 2 ? last : cell;
    fx = edge === 1 ? 1 : edge === 3 ? 0 : frac;
    fy = edge === 0 ? 0 : edge === 2 ? 1 : frac;
    upperTri = (edge === 2 && scaled < Math.fround(cells * sum)) || (edge === 3 && scaled > 0);
  } else {
    const uv = dirToOctUV(dir);
    const gridU = uv.x * ATLAS_CELLS, gridV = uv.y * ATLAS_CELLS;
    cellX = THREE.MathUtils.clamp(Math.floor(gridU), 0, ATLAS_CELLS - 1);
    cellY = THREE.MathUtils.clamp(Math.floor(gridV), 0, ATLAS_CELLS - 1);
    fx = gridU - cellX;
    fy = gridV - cellY;
    upperTri = fx < fy;
  }
  const frameCoords: ViewSelection['frameCoords'] = upperTri
    ? [
        [cellX, cellY],
        [cellX + 1, cellY + 1],
        [cellX, cellY + 1],
      ]
    : [
        [cellX, cellY],
        [cellX + 1, cellY],
        [cellX + 1, cellY + 1],
      ];
  const weights: ViewSelection['weights'] = upperTri ? [1 - fy, fx, fy - fx] : [1 - fx, fx - fy, fy];
  const len = Math.hypot(dir.x, Math.max(dir.y, 0), dir.z);
  return {
    triIndex: 2 * (cellY * ATLAS_CELLS + cellX) + Number(upperTri),
    cellX,
    cellY,
    upperTri,
    frameCoords,
    frameIndices: frameCoords.map(([x, y]) => y * ATLAS_GRID + x) as ViewSelection['frameIndices'],
    weights,
    gridU: cellX + fx,
    gridV: cellY + fy,
    elevationDeg: len ? THREE.MathUtils.radToDeg(Math.asin(Math.max(0, dir.y) / len)) : 0,
    azimuthDeg: (THREE.MathUtils.radToDeg(Math.atan2(dir.x, dir.z)) + 360) % 360,
  };
}

export function cutoutRowAt(u: number, v: number, distance: number) {
  return subgridTriangleAt(u, v, LEGACY_CUTOUT_CELLS)
    + (distance < CUTOUT_FAR - CUTOUT_VIEW_EPSILON ? CUTOUT_TRI_COUNT : 0);
}

function subgridTriangleAt(u: number, v: number, cells: number) {
  const x = Math.min(Math.floor(u), cells - 1);
  const y = Math.min(Math.floor(v), cells - 1);
  return (y * cells + x) * 2 + Number(u - x < v - y);
}

function perimeterEdge(x: number, z: number) {
  if (x >= 0 && z < 0) return 0;
  if (x > 0 && z >= 0) return 1;
  if (x <= 0 && z > 0) return 2;
  return 3;
}

function perimeterCoordinate(edge: number, x: number, z: number) {
  return perimeterComponent(edge, x, z) / (Math.abs(x) + Math.abs(z));
}

function perimeterComponent(edge: number, x: number, z: number) {
  return edge === 0 ? x : edge === 3 ? -x : z;
}

function perimeterSegment(scaled: number, sum: number, cells: number) {
  // Match the shader's Float32 product comparisons at exact seams.
  let seg = 0;
  for (let step = cells === CUTOUT_CELLS ? 16 : 8; step > 0; step >>= 1) {
    const next = seg + step;
    if (next < cells && scaled >= Math.fround(next * sum)) seg = next;
  }
  return seg;
}

function perimeterUV(edge: number, t: number, out = new THREE.Vector2()) {
  return edge & 1 ? out.set(edge === 1 ? 1 : 0, t) : out.set(t, edge === 2 ? 1 : 0);
}

export function horizonCutoutRow(x: number, y: number, z: number, distance: number) {
  x = Math.fround(x);
  y = Math.fround(y);
  z = Math.fround(z);
  const sum = Math.fround(Math.abs(x) + Math.abs(z));
  if (distance < CUTOUT_NEAR - CUTOUT_VIEW_EPSILON || sum <= 1e-8
    || y / Math.hypot(x, y, z) < CUTOUT_MIN_SIN - CUTOUT_VIEW_EPSILON) return CUTOUT_FALLBACK;
  const edge = perimeterEdge(x, z);
  const seg = perimeterSegment(Math.fround(perimeterComponent(edge, x, z) * LEGACY_CUTOUT_CELLS), sum, LEGACY_CUTOUT_CELLS);
  return CUTOUT_UPPER_ROWS + (distance < CUTOUT_FAR - CUTOUT_VIEW_EPSILON ? CUTOUT_HORIZON_TIER_ROWS : 0) + edge * LEGACY_CUTOUT_CELLS + seg;
}

export function selectCutoutRow(view: ViewSelection, dir: THREE.Vector3, distance: number) {
  if (Math.fround(dir.y) < 0) return horizonCutoutRow(dir.x, dir.y, dir.z, distance);
  return distance < CUTOUT_NEAR - CUTOUT_VIEW_EPSILON ? CUTOUT_FALLBACK : cutoutRowAt(view.gridU * 2, view.gridV * 2, distance);
}

export function selectTangramRow(dir: readonly [number, number, number], distanceR: number, nearSplitR?: number):
  { rowIndex: number; tier: 0 | 1 | 2; isHorizon: boolean; legacyRowIndex: number } {
  const near = distanceR < CUTOUT_FAR - CUTOUT_VIEW_EPSILON;
  const [dx, dy, dz] = dir;
  const y = Math.fround(dy);
  const isHorizon = y < 0;
  const tier = near && !isHorizon && nearSplitR !== undefined &&
    Math.fround(1 / Math.fround(distanceR)) > Math.fround(1 / nearSplitR) ? 2 : near ? 1 : 0;
  let rowIndex = tangramRowCount(nearSplitR);
  if (dir.every(Number.isFinite) && (dx || dy || dz) && distanceR >= CUTOUT_NEAR - CUTOUT_VIEW_EPSILON) {
    // Keep both upper tiers before the horizon tiers, as in the legacy payload.
    if (isHorizon) {
      const x = Math.fround(dx), z = Math.fround(dz);
      const sum = Math.fround(Math.abs(x) + Math.abs(z));
      if (sum > 1e-8 && y / Math.hypot(x, y, z) >= CUTOUT_MIN_SIN - CUTOUT_VIEW_EPSILON) {
        const edge = perimeterEdge(x, z);
        const scaled = Math.fround(perimeterComponent(edge, x, z) * CUTOUT_CELLS);
        rowIndex = TANGRAM_UPPER_ROWS + tier * TANGRAM_HORIZON_ROWS_PER_TIER + edge * CUTOUT_CELLS
          + perimeterSegment(scaled, sum, CUTOUT_CELLS);
      }
    } else {
      const uv = dirToOctUV(new THREE.Vector3(dx, Math.max(0, dy), dz));
      rowIndex = (tier === 2 ? TANGRAM_TOTAL_ROWS : tier * TANGRAM_UPPER_ROWS_PER_TIER)
        + subgridTriangleAt(uv.x * CUTOUT_CELLS, uv.y * CUTOUT_CELLS, CUTOUT_CELLS);
    }
  }
  return { rowIndex, tier, isHorizon, legacyRowIndex: legacyCutoutRowForTangram(rowIndex, nearSplitR) };
}

export function legacyCutoutRowForTangram(rowIndex: number, nearSplitR?: number): number {
  if (!Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= tangramRowCount(nearSplitR)) return CUTOUT_FALLBACK;
  if (rowIndex >= TANGRAM_TOTAL_ROWS) rowIndex += TANGRAM_UPPER_ROWS_PER_TIER - TANGRAM_TOTAL_ROWS;
  if (rowIndex >= TANGRAM_UPPER_ROWS) {
    return CUTOUT_UPPER_ROWS + ((rowIndex - TANGRAM_UPPER_ROWS) >> 1);
  }
  const tier = Number(rowIndex >= TANGRAM_UPPER_ROWS_PER_TIER);
  const sub = rowIndex % TANGRAM_UPPER_ROWS_PER_TIER;
  const x = (sub >> 1) % CUTOUT_CELLS, y = Math.floor((sub >> 1) / CUTOUT_CELLS);
  // When the child cell straddles the parent's diagonal, its own diagonal resolves the tie.
  const upper = (x & 1) === (y & 1) ? sub & 1 : Number((x & 1) < (y & 1));
  return tier * CUTOUT_TRI_COUNT + 2 * ((y >> 1) * LEGACY_CUTOUT_CELLS + (x >> 1)) + upper;
}

export function isHemiBasisTangramRow(rowIndex: number, nearSplitR?: number): boolean {
  return isHemiBasisRow(legacyCutoutRowForTangram(rowIndex, nearSplitR));
}

export function horizonRowSegment(row: number) {
  const i = (row - CUTOUT_UPPER_ROWS) % CUTOUT_HORIZON_TIER_ROWS;
  const edge = Math.floor(i / LEGACY_CUTOUT_CELLS), seg = i % LEGACY_CUTOUT_CELLS;
  return {
    start: perimeterUV(edge, seg / LEGACY_CUTOUT_CELLS),
    end: perimeterUV(edge, (seg + 1) / LEGACY_CUTOUT_CELLS),
    near: row >= CUTOUT_UPPER_ROWS + CUTOUT_HORIZON_TIER_ROWS,
  };
}

export function cutoutRowView(row: number) {
  if (row >= CUTOUT_UPPER_ROWS) {
    const { start, end } = horizonRowSegment(row);
    const { x: u, y: v } = start.clone().lerp(end, 0.5);
    const direction = new THREE.Vector3(u - v, -1, u + v - 1);
    return { vertices: [], ...selectViewTriangle(direction) };
  }
  const sub = row % CUTOUT_TRI_COUNT;
  return upperRowView(sub, LEGACY_CUTOUT_CELLS);
}

function upperRowView(sub: number, cells: number) {
  const x = (sub >> 1) % cells, y = Math.floor((sub >> 1) / cells);
  const upper = (sub & 1) !== 0;
  const vertices = upper ? [[x, y], [x + 1, y + 1], [x, y + 1]] : [[x, y], [x + 1, y], [x + 1, y + 1]];
  const direction = octUVToDir((x + (upper ? 1 : 2) / 3) / cells, (y + (upper ? 2 : 1) / 3) / cells);
  return { vertices, ...selectViewTriangle(direction) };
}

export function tangramRowView(rowIndex: number, nearSplitR?: number): ReturnType<typeof cutoutRowView> {
  if (!Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= tangramRowCount(nearSplitR)) throw RangeError('Outside Tangram LUT');
  if (rowIndex >= TANGRAM_TOTAL_ROWS) rowIndex -= TANGRAM_TOTAL_ROWS;
  if (rowIndex < TANGRAM_UPPER_ROWS) return upperRowView(rowIndex % TANGRAM_UPPER_ROWS_PER_TIER, CUTOUT_CELLS);
  const { start, end } = tangramHorizonRowSegment(rowIndex);
  const { x: u, y: v } = start.lerp(end, 0.5);
  return { vertices: [], ...selectViewTriangle(new THREE.Vector3(u - v, -1, u + v - 1), CUTOUT_SUBDIV) };
}

export function tangramHorizonRowSegment(rowIndex: number): { start: THREE.Vector2; end: THREE.Vector2; near: boolean } {
  const offset = rowIndex - TANGRAM_UPPER_ROWS;
  const i = offset % TANGRAM_HORIZON_ROWS_PER_TIER;
  const edge = Math.floor(i / CUTOUT_CELLS), seg = i % CUTOUT_CELLS;
  return {
    start: perimeterUV(edge, seg / CUTOUT_CELLS),
    end: perimeterUV(edge, (seg + 1) / CUTOUT_CELLS),
    near: offset >= TANGRAM_HORIZON_ROWS_PER_TIER,
  };
}

function atlasTexture(bytes: Uint8Array<ArrayBuffer>) {
  const texture = new THREE.DataTexture(
    bytes,
    ATLAS_SIZE,
    ATLAS_SIZE,
    THREE.RGBAFormat,
    THREE.UnsignedByteType
  );
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = texture.flipY = false;
  texture.colorSpace = THREE.NoColorSpace;
  texture.needsUpdate = true;
  return texture;
}

export function bakeOctahedralAtlases(_renderer: THREE.WebGLRenderer, species: SpeciesId) {
  const start = performance.now();
  const { group, triangleCount, radius, groundY } = createProceduralTree(species);
  const mesh = group.children[0] as THREE.Mesh;
  const cardHalfExtent = radius * (TILE_SIZE / (TILE_SIZE - 2 * TILE_GUTTER)) * 1.03;
  const albedoBytes = new Uint8Array(ATLAS_SIZE * ATLAS_SIZE * 4),
    normalDepthBytes = new Uint8Array(albedoBytes.length);
  rasterizeAtlas(mesh.geometry, cardHalfExtent, albedoBytes, normalDepthBytes);
  return {
    group,
    sourceTriangleCount: triangleCount,
    radius,
    cardHalfExtent,
    groundY,
    albedoBytes,
    normalDepthBytes,
    albedoAtlas: atlasTexture(albedoBytes),
    normalDepthAtlas: atlasTexture(normalDepthBytes),
    bakeMs: performance.now() - start,
  };
}
