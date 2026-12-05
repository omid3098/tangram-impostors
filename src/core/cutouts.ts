import * as THREE from 'three';
import { bakedCutouts } from './baked-cutouts';
import { decodeShapes, FALLBACK_SHAPES, FAR_OFFSET, polygonArea, STAR_OFFSET, STRIPS_OFFSET, validateAtlasCertificate } from './cutout-layout';
import { bakeOctahedralAtlases, cutoutRowAt, cutoutRowView, isHemiBasisRow, selectViewTriangle } from './octahedral';
import {
  ATLAS_GRID, ATLAS_SIZE, CUTOUT_FALLBACK, CUTOUT_HORIZON_TIER_ROWS, CUTOUT_LUT_WIDTH,
  CUTOUT_ROW_COUNT, CUTOUT_TRI_COUNT, CUTOUT_UPPER_ROWS, TILE_SIZE,
  type CutoutShapes, type EngineSnapshot, type SpeciesId, type TangramQualitySummary, type TreeAsset,
} from './types';

const TAU = 2 * Math.PI;
const METHODS = ['treeFill', 'tangram6', 'far1', 'star16', 'strips16', 'card2'] as const;
type Areas = TreeAsset['meanAreaPct'];

const areaOf = (shapes: CutoutShapes, treeFill: number): Areas => {
  const total = (method: keyof CutoutShapes) => 100 * shapes[method].reduce((sum, p) => sum + polygonArea(p), 0);
  return { treeFill, tangram6: total('tangram'), far1: total('far1'),
    star16: total('star'), strips16: total('strips'), card2: 100 };
};

function makeLut(data: Uint8Array<ArrayBuffer>, width: number, format: THREE.PixelFormat) {
  const tex = new THREE.DataTexture(data, width, CUTOUT_ROW_COUNT, format, THREE.UnsignedByteType);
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

async function unpackAtlas(value: string) {
  const compressed = new Blob([fromBase64(value)]);
  const stream = compressed.stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function average(rows: Areas[]): Areas {
  const value = areaOf(FALLBACK_SHAPES, 0);
  for (const key of METHODS) value[key] = rows.reduce((sum, row) => sum + row[key], 0) / rows.length;
  return value;
}

async function bakeCutoutsAndVerify(species: SpeciesId, albedo: Uint8Array, depth: Uint8Array) {
  const start = performance.now();
  const baked = bakedCutouts[species];
  const expectedSize = CUTOUT_LUT_WIDTH * CUTOUT_ROW_COUNT * 4;
  let bytes: Uint8Array<ArrayBuffer> | undefined;
  try {
    const decoded = fromBase64(baked.lut);
    if (decoded.length === expectedSize) bytes = decoded;
  } catch {
    // Missing or malformed lookup data uses the invalid-row markers below.
  }
  const cutoutDecodeMs = performance.now() - start;
  let validTiles: Uint8Array | undefined;
  if (bytes && typeof DecompressionStream === 'function') {
    try {
      validTiles = validateAtlasCertificate(albedo, depth, await unpackAtlas(baked.atlas));
    } catch {
      // The live atlas is still usable with the full card when its certificate cannot be verified.
    }
  }
  bytes ??= new Uint8Array(expectedSize);
  const tileFill = new Float32Array(ATLAS_GRID ** 2);
  for (let y = 2; y < ATLAS_SIZE; y += 4) for (let x = 2; x < ATLAS_SIZE; x += 4) {
    tileFill[Math.floor(y / TILE_SIZE) * ATLAS_GRID + Math.floor(x / TILE_SIZE)] += albedo[(y * ATLAS_SIZE + x) * 4 + 3] / 255;
  }
  const cutoutRows: TreeAsset['cutoutRows'] = [];
  const views: ReturnType<typeof cutoutRowView>[] = [];
  for (let i = 0; i < CUTOUT_ROW_COUNT; i++) {
    // Both distance tiers use the same atlas frames and weights.
    const viewRow = i < CUTOUT_UPPER_ROWS ? i % CUTOUT_TRI_COUNT
      : CUTOUT_UPPER_ROWS + (i - CUTOUT_UPPER_ROWS) % CUTOUT_HORIZON_TIER_ROWS;
    const view = views[viewRow] ??= cutoutRowView(viewRow);
    const offset = i * CUTOUT_LUT_WIDTH * 4;
    const data = bytes.subarray(offset, offset + CUTOUT_LUT_WIDTH * 4);
    const valid = data[3] > 0 && view.frameIndices.every((tile, j) =>
      (i >= CUTOUT_UPPER_ROWS && view.weights[j] === 0) || validTiles?.[tile] === 1);
    // Invalid rows can be recognized by each method's first fetch.
    if (!valid) {
      data[3] = 0;
      data.fill(255, 4 * STRIPS_OFFSET, 4 * STAR_OFFSET);
    }
    data[4 * (FAR_OFFSET + 1) + 2] = Number(valid);
    data[4 * (STAR_OFFSET + 4) + 2] = Number(valid);
    const shapes = valid ? decodeShapes(data, isHemiBasisRow(i)) : FALLBACK_SHAPES;
    const fill = view.frameIndices.reduce((sum, tile, j) => sum + tileFill[tile] * view.weights[j], 0);
    cutoutRows.push({ valid, shapes, area: areaOf(shapes, 100 * fill / (TILE_SIZE / 4) ** 2) });
  }
  cutoutRows.push({ valid: false, shapes: FALLBACK_SHAPES, area: areaOf(FALLBACK_SHAPES, 0) });
  const elevationCurve = [0, 10, 20, 30, 40, 50, 60, 70, 80, 85].map((elevationDeg) => {
    const e = THREE.MathUtils.degToRad(elevationDeg);
    const rows = Array.from({ length: 48 }, (_, i) => {
      const az = (i + 0.5) * TAU / 48;
      const view = selectViewTriangle(new THREE.Vector3(Math.cos(e) * Math.sin(az), Math.sin(e), Math.cos(e) * Math.cos(az)));
      return cutoutRows[cutoutRowAt(view.gridU * 2, view.gridV * 2, Infinity)].area;
    });
    const a = average(rows);
    return { elevationDeg, treeFillPct: a.treeFill, tangram6Pct: a.tangram6,
      tangramFar1Pct: a.far1, star16Pct: a.star16, strips16Pct: a.strips16, cardPct: 100 };
  });
  return {
    cutoutLut: makeLut(bytes, CUTOUT_LUT_WIDTH, THREE.RGBAIntegerFormat),
    cutoutRows, cutoutDecodeMs, cutoutInitMs: performance.now() - start, elevationCurve,
    meanAreaPct: average(cutoutRows.slice(0, CUTOUT_TRI_COUNT).map(row => row.area)),
    coverage: { ...baked.coverage, blendedOnly: false },
    tangramQuality: (baked as { quality?: TangramQualitySummary }).quality,
  };
}

export async function buildTreeAsset(renderer: THREE.WebGLRenderer, species: SpeciesId): Promise<TreeAsset> {
  const start = performance.now();
  const { group, ...bake } = bakeOctahedralAtlases(renderer, species);
  try {
    const cutouts = await bakeCutoutsAndVerify(species, bake.albedoBytes, bake.normalDepthBytes);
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

export function computeCutoutAreaForTri(asset: TreeAsset, row: number): EngineSnapshot['currentShadedPct'] {
  return asset.cutoutRows[row]?.area ?? asset.cutoutRows[CUTOUT_FALLBACK].area;
}
