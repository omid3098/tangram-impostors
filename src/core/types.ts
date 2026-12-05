import type * as THREE from 'three';

export type SpeciesId = 'broadleaf' | 'conifer' | 'windswept';

export type SceneMode = 'single' | 'forest';

export type SingleMethodId = 'tangram' | 'far1' | 'star' | 'strips' | 'card' | 'mesh';

export type ForestMethodId =
  | 'tangram6'
  | 'tangramLod'
  | 'star16'
  | 'starLod'
  | 'strips16'
  | 'card2';

export type LanguageId = 'fa' | 'en';
export type ThemeId = 'dark' | 'light';

/** Frozen octahedral atlas and LUT constants shared identically across Slices A, B, C, D. */
export const ATLAS_GRID = 8; // 8 x 8 = 64 baked views
export const ATLAS_CELLS = ATLAS_GRID - 1; // 7 x 7 = 49 cells
export const VIEW_TRI_COUNT = ATLAS_CELLS * ATLAS_CELLS * 2; // 98 barycentric view triangles
export const LEGACY_CUTOUT_CELLS = ATLAS_CELLS * 2;
export const CUTOUT_TRI_COUNT = LEGACY_CUTOUT_CELLS ** 2 * 2;
export const CUTOUT_UPPER_ROWS = CUTOUT_TRI_COUNT * 2;
export const CUTOUT_HORIZON_TIER_ROWS = LEGACY_CUTOUT_CELLS * 4;
export const CUTOUT_HORIZON_ROWS = CUTOUT_HORIZON_TIER_ROWS * 2;
export const LEGACY_TOTAL_ROWS = CUTOUT_UPPER_ROWS + CUTOUT_HORIZON_ROWS;
export const CUTOUT_ROW_COUNT = LEGACY_TOTAL_ROWS;
export const CUTOUT_SUBDIV = 4;
export const CUTOUT_CELLS = ATLAS_CELLS * CUTOUT_SUBDIV;
export const TANGRAM_UPPER_ROWS_PER_TIER = CUTOUT_CELLS ** 2 * 2;
export const TANGRAM_HORIZON_ROWS_PER_TIER = CUTOUT_CELLS * 4;
export const TANGRAM_ROWS_PER_TIER = TANGRAM_UPPER_ROWS_PER_TIER + TANGRAM_HORIZON_ROWS_PER_TIER;
export const TANGRAM_TIERS = 2;
export const TANGRAM_UPPER_ROWS = TANGRAM_UPPER_ROWS_PER_TIER * TANGRAM_TIERS;
export const TANGRAM_TOTAL_ROWS = TANGRAM_ROWS_PER_TIER * TANGRAM_TIERS;
export const CUTOUT_NEAR = 2.35;
export const CUTOUT_FAR = 6;
export const BROADLEAF_NEAR_SPLIT_R = 3.4;
export const tangramRowCount = (nearSplitR?: number) =>
  TANGRAM_TOTAL_ROWS + (nearSplitR === undefined ? 0 : TANGRAM_UPPER_ROWS_PER_TIER);
export const CUTOUT_FALLBACK = CUTOUT_ROW_COUNT;
export const CUTOUT_MIN_SIN = -0.205;
// Account for Float32 view transforms at the inclusive distance and elevation limits.
export const CUTOUT_VIEW_EPSILON = 2 ** -21;
export const TILE_SIZE = 256; // 256 x 256 px per view tile -> 2048 x 2048 crisp atlas
export const ATLAS_SIZE = ATLAS_GRID * TILE_SIZE; // 2048
export const TILE_GUTTER = 4; // 4 px inner gutter per tile edge (zero tile bleed + zero source clipping)
export const ALPHA_CUTOFF = 0.5;
export const A2C_ALPHA_MIN = 0.37;
export const MAX_PARALLAX_SHIFT = 0.18; // bounded parallax UV offset in tile space (covers 36.7 px broadleaf depth shift)

export type ForestElevationPreset = 8 | 45 | 85;

/** Each v2 baked row has four Tangram, two far, four strip, and five star texels. */
export const V2_TANGRAM_LUT_WIDTH = 4;
export const CUTOUT_LUT_WIDTH = 15;
export const TANGRAM_LUT_WIDTH = 5;
export const TANGRAM_BYTES_PER_ROW = TANGRAM_LUT_WIDTH * 4;
export const TANGRAM_TEX_ROWS_PER_SCANLINE = 128;
export const TANGRAM_TEX_WIDTH = TANGRAM_LUT_WIDTH * TANGRAM_TEX_ROWS_PER_SCANLINE;
export const TANGRAM_TEX_HEIGHT = Math.ceil(TANGRAM_TOTAL_ROWS / TANGRAM_TEX_ROWS_PER_SCANLINE);
export const TANGRAM_INVALID_WORD = 0xffffffff;
export const FAR_LUT_WIDTH = 2;
export const FAR_BYTES_PER_ROW = FAR_LUT_WIDTH * 4;
export const TANGRAM_COORD_MIN = -0.25;
export const TANGRAM_COORD_STEP = 1 / 170;
export const TANGRAM_BAND_MIN = -0.25;
export const TANGRAM_BAND_MAX = 1.25;
export const TANGRAM_FAR_MIN = -1.25;
export const TANGRAM_FAR_MAX = 2.25;
export const CUTOUT_SEAM_PAD = 1 / 1024;
export const MAX_CERTIFIED_CARD_GUARD = 0.375;
export const STAR_RADIUS_UV = 1.2;
export const ATLAS_CERT_BLOCK = 4;

/** Strips LUT: width=4 RGBA8 texels x height=98 rows = 1,568 bytes (8 rows x [xL, xR]). */
export const STRIPS_LUT_WIDTH = 4;
export const STRIPS_ROWS = 8;

/** Star LUT: width=5 RGBA8 texels x height=98 rows = 1,960 bytes (16 rays + [cx, cy]). */
export const STAR_LUT_WIDTH = 5;
export const STAR_RAYS = 16;
export const LEGACY_LUT_WIDTH = FAR_LUT_WIDTH + STRIPS_LUT_WIDTH + STAR_LUT_WIDTH;

export type CutoutPoint = [number, number];
export type CutoutPolygon = CutoutPoint[];
export type CutoutShapes = Record<Exclude<SingleMethodId, 'mesh'>, CutoutPolygon[]>;

export type TangramFallbackReason = 'none' | 'mode' | 'guard' | 'invalid';

export interface TangramRow {
  readonly valid: boolean;
  readonly triCount: 3 | 4 | 5 | 6;
  readonly vertexCount: 5 | 6 | 7 | 8;
  readonly vertices: readonly [number, number][];
  readonly boundary: readonly number[];
  readonly triangles: readonly [number, number, number][];
  readonly word: number;
  readonly nominalArea: number;
  readonly minAngleDeg: number;
}

export interface EffectiveTangramState {
  readonly useCardFallback: boolean;
  readonly reason: TangramFallbackReason;
  readonly activeTriangles: 2 | 3 | 4 | 5 | 6;
  readonly rowIndex: number;
  readonly cardGuard: number;
}

export interface FineAtlasCertificate {
  readonly version: 1;
  readonly grid: number;
  readonly tileSize: number;
  readonly blockSize: number;
  readonly fineAlphaBlockCount: number;
  readonly fineAlphaBase64: string;
  readonly fineDepthBlockCount: number;
  readonly fineDepthBase64: string;
}

export interface ElevationSample {
  elevationDeg: number;
  treeFillPct: number;
  tangram6Pct: number;
  tangramFar1Pct: number;
  star16Pct: number;
  strips16Pct: number;
  cardPct: number;
}

export interface CoverageVerification {
  testedViews: number;
  blendedOnly: boolean;
  tangram6CutoffPx: number;
  tangramFar1CutoffPx: number;
  star16CutoffPx: number;
  strips16CutoffPx: number;
  totalOpaqueReferencePx: number;
}

export interface TangramQualitySummary {
  minAngleDeg: number;
  minAngleGuard48Deg: number;
  minAngleGuard24Deg: number;
  maxAspect: number;
  maxSlope: number;
  sliverCount: number;
  activeTriangles: number;
  totalRows: number;
  minAngleRuntimeGuardDeg?: number;
  maxTestedGuard?: number;
  minActiveTriangles?: number;
  verifiedMsaaSamples?: number;
  certifiedModes?: 'blend+parallax' | 'all';
  fineCertificateBytes?: number;
}

export interface BakedSpeciesCutouts {
  lut?: string;
  cutoutLutGzipBase64?: string;
  nearSplitR?: number;
  atlas: string;
  coverage: Omit<CoverageVerification, 'blendedOnly'>;
  quality?: TangramQualitySummary;
  tangramV3Base64?: string;
  fineCert?: FineAtlasCertificate;
}

export interface TreeAsset {
  species: SpeciesId;
  meshGroup: THREE.Group;
  sourceTriangleCount: number;
  radius: number;
  /** Exact ortho half-extent used during atlas bake so 100% of source geometry stays inside the gutter. */
  cardHalfExtent: number;
  groundY: number;
  /** 2048x2048 RGBA8 albedo + alpha atlas texture (edge-bleed dilated, clamped per tile, no mips). */
  albedoAtlas: THREE.DataTexture;
  /** 2048x2048 RGBA8 world-normal RGB (edge-bleed dilated, neutral bg) + signed depth A atlas texture. */
  normalDepthAtlas: THREE.DataTexture;
  /** Raw RGBA bytes (ATLAS_SIZE*ATLAS_SIZE*4) kept for fast CPU diagnostics & LUT verification. */
  albedoBytes: Uint8Array;
  normalDepthBytes: Uint8Array;
  cutoutLut: THREE.DataTexture;
  tangramLut: THREE.DataTexture;
  tangramRows: readonly TangramRow[];
  tangramAssetValid: boolean;
  nearSplitR?: number;
  lutBytes: EngineSnapshot['lutBytes'];
  cutoutRows: {
    valid: boolean;
    shapes: CutoutShapes;
    area: TreeAsset['meanAreaPct'];
  }[];
  cutoutDecodeMs: number;
  cutoutInitMs: number;
  elevationCurve: ElevationSample[];
  meanAreaPct: {
    treeFill: number;
    tangram6: number;
    far1: number;
    star16: number;
    strips16: number;
    card2: number;
  };
  coverage: CoverageVerification;
  tangramQuality?: TangramQualitySummary;
  bakeMs: number;
}

export interface ViewSelection {
  triIndex: number; // 0..97
  cellX: number;
  cellY: number;
  upperTri: boolean;
  frameIndices: [number, number, number]; // linear 0..63
  frameCoords: [[number, number], [number, number], [number, number]];
  weights: [number, number, number];
  gridU: number; // 0..7
  gridV: number; // 0..7
  elevationDeg: number;
  azimuthDeg: number;
}

export interface BenchmarkRow {
  method: ForestMethodId;
  elevationDeg: number;
  medianMs: number;
  p95Ms: number;
  timingKind: 'gpu-query' | 'frame-interval';
  sampleCount: number;
  visibleTrees: number;
  submittedTriangles: number;
  activeTriangles: number;
  midCount: number;
  farCount: number;
  drawCalls: number;
  /** Full unclipped submitted shaded area ratio (% of a 1x1 card) including any overhang outside [0,1]^2. */
  meanShadedPct: number;
}

export interface BenchmarkReport {
  species: SpeciesId;
  treeCount: number;
  lodThresholdPx: number;
  blend: boolean;
  parallax: boolean;
  frustumCulled: boolean;
  rendererLabel: string;
  isSoftwareRenderer: boolean;
  timingKind: 'gpu-query' | 'frame-interval';
  rows: BenchmarkRow[];
}

export interface EngineState {
  sceneMode: SceneMode;
  species: SpeciesId;
  singleMethod: SingleMethodId;
  forestMethod: ForestMethodId;
  wireframe: boolean;
  blend: boolean;
  parallax: boolean;
  spin: boolean;
  lodColorTint: boolean;
  forestElevationDeg: ForestElevationPreset | null;
}

export interface EngineSnapshot {
  state: EngineState;
  view: ViewSelection;
  sourceTriangleCount: number;
  cutoutFallback: boolean;
  /** Active non-degenerate triangles for the current view and method. */
  activeTriangles: number;
  /** Active non-degenerate Tangram triangles for the current view, or 2 on fallback. */
  tangramActiveTriangles: number;
  tangramFallbackActive: boolean;
  tangramFallbackReason: TangramFallbackReason;
  tangramQuality?: TangramQualitySummary | null;
  cutoutQuality?: TangramQualitySummary | null;
  currentShadedPct: {
    treeFill: number;
    tangram6: number;
    far1: number;
    star16: number;
    strips16: number;
    card2: number;
  };
  meanAreaPct: TreeAsset['meanAreaPct'];
  elevationCurve: ElevationSample[];
  coverage: CoverageVerification;
  bakeMs: number;
  lutBytes: {
    tangram: number;
    far: number;
    strips: number;
    star: number;
  };
  forestStats: {
    treeCount: number;
    visibleCount: number;
    submittedTriangles: number;
    /** Non-degenerate active triangles across visible forest instances. */
    activeTriangles: number;
    midCount: number;
    farCount: number;
    drawCalls: number;
    meanShadedPct: number;
    liveMs: number;
    timingKind: 'gpu-query' | 'frame-interval';
    rendererLabel: string;
    isSoftwareRenderer: boolean;
  };
  benchmarkReport: BenchmarkReport | null;
  benchmarkRunning: boolean;
  benchmarkProgress: number; // 0..1
}

export interface EngineController {
  getState(): EngineState;
  getSnapshot(): EngineSnapshot;
  getActiveAsset(): TreeAsset;
  setSceneMode(mode: SceneMode): void;
  setSpecies(species: SpeciesId): Promise<void>;
  setSingleMethod(method: SingleMethodId): void;
  setForestMethod(method: ForestMethodId): void;
  setToggle(key: 'wireframe' | 'blend' | 'parallax' | 'spin' | 'lodColorTint', value: boolean): void;
  setForestElevation(deg: ForestElevationPreset): void;
  setTheme(theme: ThemeId): void;
  setLanguage(lang: LanguageId): void;
  runBenchmark(): Promise<BenchmarkReport>;
  cancelBenchmark(): void;
  attachDiagnostics(canvases: {
    atlas: HTMLCanvasElement;
    cutout?: HTMLCanvasElement | null;
    waste: HTMLCanvasElement;
  }): void;
  resize(): void;
  subscribe(listener: (snapshot: EngineSnapshot) => void): () => void;
  dispose(): void;
}
