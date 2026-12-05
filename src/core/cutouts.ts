import * as THREE from 'three';
import { bakedCutouts } from './baked-cutouts';
import {
  decodeLegacyShapes, FALLBACK_SHAPES, FAR_OFFSET, LEGACY_STAR_OFFSET, LEGACY_STRIPS_OFFSET, packTangramTexture,
  polygonArea, validateAtlasCertificate, validateLiveFineAtlasCertificate,
} from './cutout-layout';
import { bakeOctahedralAtlases, cutoutRowView, isHemiBasisRow, selectTangramRow } from './octahedral';
import {
  ATLAS_CERT_BLOCK, ATLAS_GRID, ATLAS_SIZE, CUTOUT_FALLBACK, CUTOUT_HORIZON_TIER_ROWS, CUTOUT_LUT_WIDTH,
  CUTOUT_TRI_COUNT, CUTOUT_UPPER_ROWS, FAR_BYTES_PER_ROW, LEGACY_LUT_WIDTH, LEGACY_TOTAL_ROWS, STAR_LUT_WIDTH,
  STRIPS_LUT_WIDTH, TANGRAM_BYTES_PER_ROW, TANGRAM_TEX_ROWS_PER_SCANLINE, TANGRAM_TEX_WIDTH, tangramRowCount,
  TANGRAM_UPPER_ROWS_PER_TIER, TILE_SIZE,
  type BakedSpeciesCutouts, type CutoutShapes, type EngineSnapshot, type SpeciesId, type TangramRow, type TreeAsset,
} from './types';

const TAU = 2 * Math.PI;
const METHODS = ['treeFill', 'tangram6', 'far1', 'star16', 'strips16', 'card2'] as const;
type Areas = TreeAsset['meanAreaPct'];

const areaOf = (shapes: CutoutShapes, treeFill: number): Areas => {
  const total = (method: keyof CutoutShapes) => 100 * shapes[method].reduce((sum, p) => sum + polygonArea(p), 0);
  return { treeFill, tangram6: total('tangram'), far1: total('far1'),
    star16: total('star'), strips16: total('strips'), card2: 100 };
};

function makeLut(data: Uint8Array<ArrayBuffer>, width: number, height: number) {
  const tex = new THREE.DataTexture(data, width, height, THREE.RGBAIntegerFormat, THREE.UnsignedByteType);
  tex.internalFormat = 'RGBA8UI';
  tex.minFilter = tex.magFilter = THREE.NearestFilter;
  tex.flipY = tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function fromBase64(value: string) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function unpackGzip(value: string) {
  const compressed = new Blob([fromBase64(value)]);
  const stream = compressed.stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export function decodeLegacyLut(baked: BakedSpeciesCutouts) {
  return baked.cutoutLutGzipBase64 ? unpackGzip(baked.cutoutLutGzipBase64) : fromBase64(baked.lut ?? '');
}

function average(rows: Areas[]): Areas {
  const value = areaOf(FALLBACK_SHAPES, 0);
  for (const key of METHODS) value[key] = rows.reduce((sum, row) => sum + row[key], 0) / rows.length;
  return value;
}

const tangramAreaPct = (row?: TangramRow) => row?.valid ? 100 * row.nominalArea : 100;

export async function loadBakedCutouts(baked: BakedSpeciesCutouts, albedo: Uint8Array, depth: Uint8Array):
  Promise<Pick<TreeAsset, 'nearSplitR' | 'cutoutLut' | 'tangramLut' | 'tangramRows' | 'tangramAssetValid' | 'lutBytes'
    | 'cutoutRows' | 'cutoutDecodeMs' | 'cutoutInitMs' | 'elevationCurve' | 'meanAreaPct' | 'coverage' | 'tangramQuality'>> {
  const start = performance.now();
  const compactStride = LEGACY_LUT_WIDTH * 4;
  const v2Stride = CUTOUT_LUT_WIDTH * 4;
  const legacyBytes = new Uint8Array(compactStride * LEGACY_TOTAL_ROWS);
  const legacyBakedValid = new Uint8Array(LEGACY_TOTAL_ROWS);
  try {
    const decoded = await decodeLegacyLut(baked);
    if (decoded.length === legacyBytes.length) {
      legacyBytes.set(decoded);
      for (let i = 0; i < LEGACY_TOTAL_ROWS; i++) legacyBakedValid[i] = Number(decoded[i * compactStride + 6] > 0);
    } else if (decoded.length === v2Stride * LEGACY_TOTAL_ROWS) {
      for (let i = 0; i < LEGACY_TOTAL_ROWS; i++) {
        const start = i * v2Stride;
        legacyBakedValid[i] = Number(decoded[start + 3] > 0);
        legacyBytes.set(decoded.subarray(start + 4 * FAR_OFFSET, start + v2Stride), i * compactStride);
      }
    }
  } catch {
    // Missing or malformed comparison data leaves every comparison row invalid.
  }
  let tangramBytes: Uint8Array | undefined;
  try {
    if (baked.tangramV3Base64) tangramBytes = fromBase64(baked.tangramV3Base64);
  } catch {
    // The texture packer fills absent rows with the invalid Tangram sentinel.
  }
  const cutoutDecodeMs = performance.now() - start;
  let validTiles: Uint8Array | undefined;
  if (typeof DecompressionStream === 'function') {
    try {
      validTiles = validateAtlasCertificate(albedo, depth, await unpackGzip(baked.atlas));
    } catch {
      // The live atlas is still usable with the full card when its certificate cannot be verified.
    }
  }
  const fine = baked.fineCert;
  const rowCount = tangramRowCount(baked.nearSplitR);
  const tangramAssetValid = tangramBytes?.length === rowCount * TANGRAM_BYTES_PER_ROW
    && validTiles?.every(tile => tile === 1) === true
    && fine?.grid === ATLAS_GRID && fine.tileSize === TILE_SIZE
    && validateLiveFineAtlasCertificate(fine, albedo, depth).valid;
  const { data: tangramTexels, rows: tangramRows } = packTangramTexture(tangramAssetValid ? tangramBytes : undefined, rowCount);
  const tileFill = new Float32Array(ATLAS_GRID ** 2);
  for (let y = 2; y < ATLAS_SIZE; y += ATLAS_CERT_BLOCK) for (let x = 2; x < ATLAS_SIZE; x += ATLAS_CERT_BLOCK) {
    tileFill[Math.floor(y / TILE_SIZE) * ATLAS_GRID + Math.floor(x / TILE_SIZE)] += albedo[(y * ATLAS_SIZE + x) * 4 + 3] / 255;
  }
  const cutoutRows: TreeAsset['cutoutRows'] = [];
  const views: ReturnType<typeof cutoutRowView>[] = [];
  for (let i = 0; i < LEGACY_TOTAL_ROWS; i++) {
    // Both distance tiers use the same atlas frames and weights.
    const viewRow = i < CUTOUT_UPPER_ROWS ? i % CUTOUT_TRI_COUNT
      : CUTOUT_UPPER_ROWS + (i - CUTOUT_UPPER_ROWS) % CUTOUT_HORIZON_TIER_ROWS;
    const view = views[viewRow] ??= cutoutRowView(viewRow);
    const offset = i * compactStride;
    const data = legacyBytes.subarray(offset, offset + compactStride);
    const valid = legacyBakedValid[i] === 1 && view.frameIndices.every((tile, j) =>
      (i >= CUTOUT_UPPER_ROWS && view.weights[j] === 0) || validTiles?.[tile] === 1);
    // Invalid rows can be recognized by each method's first fetch.
    if (!valid) data.fill(255, 4 * LEGACY_STRIPS_OFFSET, 4 * LEGACY_STAR_OFFSET);
    data[6] = Number(valid);
    data[4 * (LEGACY_STAR_OFFSET + 4) + 2] = Number(valid);
    const shapes = valid ? decodeLegacyShapes(data, isHemiBasisRow(i)) : FALLBACK_SHAPES;
    const fill = view.frameIndices.reduce((sum, tile, j) => sum + tileFill[tile] * view.weights[j], 0);
    cutoutRows.push({ valid, shapes, area: areaOf(shapes, 100 * fill / (TILE_SIZE / ATLAS_CERT_BLOCK) ** 2) });
  }
  cutoutRows.push({ valid: false, shapes: FALLBACK_SHAPES, area: areaOf(FALLBACK_SHAPES, 0) });
  const elevationCurve = [0, 10, 20, 30, 40, 50, 60, 70, 80, 85].map((elevationDeg) => {
    const e = THREE.MathUtils.degToRad(elevationDeg);
    const rows = Array.from({ length: 48 }, (_, i) => {
      const az = (i + 0.5) * TAU / 48;
      const { legacyRowIndex, rowIndex } = selectTangramRow([Math.cos(e) * Math.sin(az), Math.sin(e), Math.cos(e) * Math.cos(az)], Infinity, baked.nearSplitR);
      return { ...cutoutRows[legacyRowIndex].area, tangram6: tangramAreaPct(tangramRows[rowIndex]) };
    });
    const a = average(rows);
    return { elevationDeg, treeFillPct: a.treeFill, tangram6Pct: a.tangram6,
      tangramFar1Pct: a.far1, star16Pct: a.star16, strips16Pct: a.strips16, cardPct: 100 };
  });
  return {
    cutoutLut: makeLut(legacyBytes, LEGACY_LUT_WIDTH, LEGACY_TOTAL_ROWS),
    nearSplitR: baked.nearSplitR,
    tangramLut: makeLut(tangramTexels, TANGRAM_TEX_WIDTH, Math.ceil(rowCount / TANGRAM_TEX_ROWS_PER_SCANLINE)),
    tangramRows, tangramAssetValid,
    lutBytes: { tangram: TANGRAM_BYTES_PER_ROW * rowCount, far: FAR_BYTES_PER_ROW * LEGACY_TOTAL_ROWS,
      strips: STRIPS_LUT_WIDTH * 4 * LEGACY_TOTAL_ROWS, star: STAR_LUT_WIDTH * 4 * LEGACY_TOTAL_ROWS },
    cutoutRows, cutoutDecodeMs, cutoutInitMs: performance.now() - start, elevationCurve,
    meanAreaPct: { ...average(cutoutRows.slice(0, CUTOUT_TRI_COUNT).map(row => row.area)),
      tangram6: tangramRows.slice(0, TANGRAM_UPPER_ROWS_PER_TIER)
        .reduce((sum, row) => sum + tangramAreaPct(row), 0) / TANGRAM_UPPER_ROWS_PER_TIER },
    coverage: { ...baked.coverage, blendedOnly: tangramAssetValid },
    tangramQuality: tangramAssetValid ? baked.quality : undefined,
  };
}

export async function buildTreeAsset(renderer: THREE.WebGLRenderer, species: SpeciesId): Promise<TreeAsset> {
  const start = performance.now();
  const { group, ...bake } = bakeOctahedralAtlases(renderer, species);
  try {
    const cutouts = await loadBakedCutouts(bakedCutouts[species], bake.albedoBytes, bake.normalDepthBytes);
    return { species, meshGroup: group, ...bake, ...cutouts, bakeMs: performance.now() - start };
  } catch (error) {
    bake.albedoAtlas.dispose();
    bake.normalDepthAtlas.dispose();
    group.traverse(object => {
      if (object instanceof THREE.Mesh) {
        object.geometry.dispose();
        for (const material of [object.material].flat()) material.dispose();
      }
    });
    throw error;
  }
}

export function computeCutoutAreaForTri(asset: TreeAsset, legacyRow: number, tangramRowIndex?: number): EngineSnapshot['currentShadedPct'] {
  const area = (asset.cutoutRows[legacyRow] ?? asset.cutoutRows[CUTOUT_FALLBACK]).area;
  return tangramRowIndex === undefined ? area : { ...area, tangram6: tangramAreaPct(asset.tangramRows[tangramRowIndex]) };
}
