import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BAND_SCALE } from '../core/cutout-layout';
import { buildTreeAsset, computeCutoutAreaForTri } from '../core/cutouts';
import { cutoutRowAt, horizonCutoutRow, selectCutoutRow, selectViewTriangle, uprightCardBasis } from '../core/octahedral';
import {
  ATLAS_CELLS, CUTOUT_FALLBACK, CUTOUT_LUT_WIDTH, CUTOUT_NEAR, CUTOUT_ROW_COUNT, CUTOUT_SEAM_PAD, CUTOUT_VIEW_EPSILON,
  STAR_LUT_WIDTH, STRIPS_LUT_WIDTH, TANGRAM_LUT_WIDTH,
  type BenchmarkReport, type EngineController, type EngineSnapshot, type EngineState, type ForestElevationPreset, type ForestMethodId,
  type LanguageId, type SingleMethodId, type SpeciesId, type ThemeId, type TreeAsset,
} from '../core/types';
import { getRendererIdentity, runForestBenchmark, type ForestDrawStats } from './benchmark';
import { createDiagnostics } from './diagnostics';
import {
  createCard2Geometry, createFar1Geometry, createImpostorDepthMaterial, createImpostorMaterial,
  createImpostorUniforms, createImpostorWireframe, createStar16Geometry, createStrips16Geometry,
  createTangram6Geometry, setImpostorBounds, WIREFRAME_COLORS, type ImpostorMethod,
} from './shaders';

const TREE_COUNT = 50_000;
const LOD_THRESHOLD_PX = 18;
const FOREST_SPAN = 660;
const TERRAIN_SIZE = FOREST_SPAN + 190;
const TERRAIN_SEGMENTS = 96;
const FOREST_GRID = 8;
const FOREST_STRIDE = 17;
const FOREST_TARGET_LIMIT = FOREST_SPAN * 0.42;
const FOREST_KEYS = new Set(['w', 'a', 's', 'd', 'arrowup', 'arrowleft', 'arrowdown', 'arrowright']);
const NOTIFY_INTERVAL_MS = 100;
const FOREST_PREVIEW_FRAMES = 8;
const ANGLE = THREE.MathUtils.degToRad;
const TRIANGLES: Record<ImpostorMethod, number> = { tangram: 6, far1: 2, star: 16, strips: 16, card: 2 };
const AREA_KEY: Record<ImpostorMethod, keyof TreeAsset['meanAreaPct']> = {
  tangram: 'tangram6', far1: 'far1', star: 'star16', strips: 'strips16', card: 'card2',
};
const FOREST_MODE: Record<ForestMethodId, { method: ImpostorMethod; lod: boolean }> = {
  tangram6: { method: 'tangram', lod: false },
  tangramLod: { method: 'tangram', lod: true },
  star16: { method: 'star', lod: false },
  starLod: { method: 'star', lod: true },
  strips16: { method: 'strips', lod: false },
  card2: { method: 'card', lod: false },
};

const initialState: EngineState = {
  sceneMode: 'single', species: 'broadleaf', singleMethod: 'tangram', forestMethod: 'tangramLod',
  wireframe: true, blend: true, parallax: true, spin: false, lodColorTint: false, forestElevationDeg: 8,
};

function terrainHeight(x: number, z: number) {
  return Math.sin(x * 0.023 + z * 0.007) * 3.2 + Math.cos(z * 0.026 - x * 0.008) * 3.6
    + Math.sin((x + z) * 0.051) * 0.8;
}

function createTerrain() {
  const geometry = new THREE.PlaneGeometry(TERRAIN_SIZE, TERRAIN_SIZE, TERRAIN_SEGMENTS, TERRAIN_SEGMENTS);
  geometry.rotateX(-Math.PI / 2);
  const position = geometry.getAttribute('position');
  const colors = new Float32Array(position.count * 3);
  const low = new THREE.Color(0x303f37);
  const high = new THREE.Color(0x4d5540);
  const color = new THREE.Color();
  for (let i = 0; i < position.count; i++) {
    const height = terrainHeight(position.getX(i), position.getZ(i));
    position.setY(i, height);
    color.copy(low).lerp(high, (height + 8) / 16).toArray(colors, i * 3);
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ vertexColors: true }));
}

export function createForestLayout() {
  const data = new Float32Array(TREE_COUNT * 4);
  let seed = 0xad291ac7;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  for (let i = 0; i < data.length; i += 4) {
    const x = (random() - 0.5) * FOREST_SPAN;
    const z = (random() - 0.5) * FOREST_SPAN;
    data[i] = x + Math.sin(z * 0.039) * 10;
    data[i + 1] = z + Math.sin(x * 0.051) * 8;
    data[i + 2] = 3.2 + random() * 5.2 + random() * 1.9;
    data[i + 3] = random() * Math.PI * 2;
  }
  return data;
}

export function packForest(layout: Float32Array, asset: TreeAsset) {
  const chunks = Array.from({ length: FOREST_GRID ** 2 }, () => ({ box: new THREE.Box3(), start: 0, end: 0 }));
  const chunkIndices = new Uint8Array(TREE_COUNT);
  const cell = (world: number) => THREE.MathUtils.clamp(Math.floor((world / FOREST_SPAN + 0.5) * FOREST_GRID), 0, FOREST_GRID - 1);
  for (let tree = 0; tree < TREE_COUNT; tree++) {
    const i = tree * 4;
    const chunk = cell(layout[i]) + FOREST_GRID * cell(layout[i + 1]);
    chunkIndices[tree] = chunk;
    chunks[chunk].end += FOREST_STRIDE;
  }
  let start = 0;
  for (const chunk of chunks) {
    chunk.start = start;
    chunk.end += start;
    start = chunk.end;
  }
  const offsets = chunks.map((chunk) => chunk.start);
  const packed = new Float32Array(start);
  const matrix = new THREE.Matrix4();
  const corner = new THREE.Vector3();
  for (let tree = 0; tree < TREE_COUNT; tree++) {
    const i = tree * 4;
    const chunk = chunkIndices[tree];
    const offset = offsets[chunk];
    offsets[chunk] += FOREST_STRIDE;
    const x = layout[i];
    const z = layout[i + 1];
    const yaw = layout[i + 3];
    const scale = layout[i + 2] / (2 * asset.radius);
    const y = Math.fround(terrainHeight(x, z) - asset.groundY * scale);
    const c = Math.cos(yaw) * scale;
    const s = Math.sin(yaw) * scale;
    matrix.set(c, 0, s, x, 0, scale, 0, y, -s, 0, c, z, 0, 0, 0, 1).toArray(packed, offset);
    // The color pass clips every method to the same live card.
    const radius = Math.fround(asset.cardHalfExtent * 1.75 * scale);
    packed[offset + 16] = radius;
    chunks[chunk].box.expandByPoint(corner.set(x - radius, y - radius, z - radius));
    chunks[chunk].box.expandByPoint(corner.set(x + radius, y + radius, z + radius));
  }
  return { packed, chunks };
}

export function forestPresetPosition(position: THREE.Vector3, elevation: ForestElevationPreset) {
  return position.setFromSphericalCoords(282, ANGLE(90 - elevation), ANGLE(36));
}

function activeTrianglesForRow(asset: TreeAsset, row: number, method: ImpostorMethod) {
  let count = 0;
  for (const polygon of asset.cutoutRows[row].shapes[method]) {
    const a = polygon[0];
    for (let i = 2; i < polygon.length; i++) {
      const b = polygon[i - 1], c = polygon[i];
      const twiceArea = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      if (Math.abs(twiceArea) > 2e-10) count++;
    }
  }
  return count;
}

function tangramGuardThresholds(asset: TreeAsset) {
  const bytes = asset.cutoutLut.image.data as Uint8Array;
  return asset.cutoutRows.map(({ valid }, row) => {
    const thresholds: number[] = [];
    if (!valid) return thresholds;
    const start = row * CUTOUT_LUT_WIDTH * 4;
    for (let band = 0; band < 3; band++) {
      const height = bytes[start + band + 1] - bytes[start + band];
      const offset = start + (band + 1) * 4;
      const l0 = bytes[offset], r0 = bytes[offset + 1], l1 = bytes[offset + 2], r1 = bytes[offset + 3];
      const bottom = r0 - l0, top = r1 - l1;
      if (height <= 0 || (bottom === 0 && top === 0)) continue;
      // Below the shader's seam pad, the outward MSAA offset must reopen a pinched edge.
      const narrowWidth = Math.min(bottom, top) * BAND_SCALE - Math.abs(top - bottom) / height * CUTOUT_SEAM_PAD;
      if (narrowWidth < 0) {
        const normals = Math.hypot(1, (l1 - l0) / height) + Math.hypot(1, (r1 - r0) / height);
        thresholds.push(-narrowWidth / normals);
      }
    }
    return thresholds;
  });
}

function collapsedColorTips(thresholds: number[], eye: THREE.Vector3, extent: number, backward: THREE.Vector3, sampleGuard: number) {
  const normal = eye.clone().setY(Math.max(0, eye.y));
  const distanceSquared = normal.lengthSq();
  const { right, up } = uprightCardBasis(normal.normalize());
  const farW = eye.dot(backward) + extent * (Math.abs(right.dot(backward)) + Math.abs(up.dot(backward)));
  const guard = sampleGuard * farW / extent * (1 + extent ** 2 / Math.max(distanceSquared, 1e-8));
  let collapsed = 0;
  for (const threshold of thresholds) if (guard <= threshold) collapsed++;
  return collapsed;
}

export async function createEngine(container: HTMLElement): Promise<EngineController> {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  const gl = renderer.getContext();
  const hasMsaa = gl.getParameter(gl.SAMPLE_BUFFERS) > 0 && gl.getParameter(gl.SAMPLES) > 1;
  let asset: TreeAsset;
  try {
    asset = await buildTreeAsset(renderer, 'broadleaf');
  } catch (error) {
    renderer.dispose();
    throw error;
  }
  const assets = new Map<SpeciesId, TreeAsset>([['broadleaf', asset]]);
  const identity = getRendererIdentity(gl);
  const canvas = renderer.domElement;
  const tangramThresholds = new WeakMap<TreeAsset, number[][]>();
  const cardEye = new THREE.Vector3();
  const cameraBackward = new THREE.Vector3();
  function getTangramThresholds() {
    let thresholds = tangramThresholds.get(asset);
    if (!thresholds) {
      thresholds = tangramGuardThresholds(asset);
      tangramThresholds.set(asset, thresholds);
    }
    return thresholds;
  }
  function sampleGuardFor(camera: THREE.PerspectiveCamera) {
    const projection = camera.projectionMatrix.elements;
    return 0.405 / Math.min(canvas.width * projection[0], canvas.height * projection[5]);
  }
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', 'نمای سه‌بعدی درخت');
  canvas.style.display = 'block';
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  container.append(canvas);
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const state = { ...initialState };
  let theme: ThemeId = 'dark';
  let language: LanguageId = 'fa';
  const singleScene = new THREE.Scene();
  const forestScene = new THREE.Scene();
  const singleCamera = new THREE.PerspectiveCamera(36, 1, 0.02, 100);
  const forestCamera = new THREE.PerspectiveCamera(40, 1, 0.5, 1250);
  const benchmarkCamera = forestCamera.clone();
  const controls = new OrbitControls(singleCamera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.09;
  controls.enablePan = false;
  controls.minPolarAngle = ANGLE(90 - 86);
  controls.maxPolarAngle = ANGLE(90 - 1);
  controls.autoRotateSpeed = 1.15;
  controls.target.y = -0.52 * asset.radius;
  singleCamera.position.setFromSphericalCoords(asset.radius * 7.35, ANGLE(90 - 18), ANGLE(35));
  controls.update();
  const forestControls = new OrbitControls(forestCamera, canvas);
  forestControls.enableDamping = true;
  forestControls.dampingFactor = 0.09;
  forestControls.enablePan = true;
  forestControls.screenSpacePanning = false;
  forestControls.minPolarAngle = ANGLE(90 - 86);
  forestControls.maxPolarAngle = ANGLE(90 - 3);
  forestControls.minDistance = 24;
  forestControls.maxDistance = 520;
  forestPresetPosition(forestCamera.position, initialState.forestElevationDeg!);
  forestControls.update();
  forestControls.enabled = false;

  const geometries = {
    tangram: createTangram6Geometry(asset.cardHalfExtent), far1: createFar1Geometry(asset.cardHalfExtent),
    star: createStar16Geometry(asset.cardHalfExtent), strips: createStrips16Geometry(asset.cardHalfExtent),
    card: createCard2Geometry(asset.cardHalfExtent),
  };
  const methods = Object.keys(geometries) as ImpostorMethod[];
  const viewPosition = new THREE.Vector3();
  const uniforms = createImpostorUniforms(asset, viewPosition, hasMsaa);
  const farUniforms = { ...uniforms, uLodTint: { value: new THREE.Color(0) } };
  const singleUniforms = { ...uniforms, uLodTint: { value: new THREE.Color(0) } };
  const materials = new Map(methods.map((method) => [method, createImpostorMaterial(method, uniforms)]));
  const singleMaterials = new Map(methods.map((method) => [method, createImpostorMaterial(method, singleUniforms)]));
  const depthMaterials = new Map(methods.map((method) => [method, createImpostorDepthMaterial(method, singleUniforms)]));
  const wires = new Map(methods.map((method) => [method, createImpostorWireframe(method, geometries[method], singleUniforms)]));
  const farMaterial = createImpostorMaterial('far1', farUniforms);
  const hero = new THREE.Mesh(geometries.tangram, singleMaterials.get('tangram')!);
  hero.castShadow = true;
  hero.onBeforeShadow = renderer => {
    const material = hero.customDepthMaterial as THREE.ShaderMaterial;
    renderer.getCurrentViewport(material.uniforms.uViewport.value);
    material.uniformsNeedUpdate = true;
  };
  singleScene.add(hero, asset.meshGroup);
  for (const wire of wires.values()) singleScene.add(wire);

  const grid = new THREE.GridHelper(34, 34, 0x627790, 0x52667f);
  grid.material.transparent = true;
  grid.material.opacity = 0.23;
  grid.material.depthWrite = false;
  const shadowFloor = new THREE.Mesh(new THREE.PlaneGeometry(34, 34), new THREE.ShadowMaterial({ opacity: 0.29, depthWrite: false }));
  shadowFloor.rotation.x = -Math.PI / 2;
  shadowFloor.receiveShadow = true;
  const sun = new THREE.DirectionalLight(0xffeed9, 1.8);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.bias = -0.00015;
  singleScene.add(grid, shadowFloor, sun, new THREE.HemisphereLight(0xdde8ff, 0x88785f, 1.7));

  const terrain = createTerrain();
  const terrainPositions = terrain.geometry.getAttribute('position');
  forestScene.fog = new THREE.Fog(0x111622, uniforms.uFogRange.value.x, uniforms.uFogRange.value.y);
  const midBatch = new THREE.InstancedMesh(geometries.tangram, materials.get('tangram')!, TREE_COUNT);
  const farBatch = new THREE.InstancedMesh(geometries.far1, farMaterial, TREE_COUNT);
  for (const batch of [midBatch, farBatch]) {
    batch.count = 0;
    batch.frustumCulled = false;
    batch.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    forestScene.add(batch);
  }
  forestScene.add(terrain);

  let forestLayout: Float32Array | undefined;
  const packedForests = new Map<SpeciesId, ReturnType<typeof packForest>>();
  const projection = new THREE.Matrix4();
  const layoutProjection = new THREE.Matrix4();
  const layoutView = new THREE.Matrix4();
  const forestFrustum = new THREE.Frustum();
  const treeSphere = new THREE.Sphere();
  const nearBins = new Uint32Array(CUTOUT_ROW_COUNT + 1);
  const farBins = new Uint32Array(CUTOUT_ROW_COUNT + 1);
  const meanNear = new Float64Array(methods.length);
  const meanFar = new Float64Array(methods.length);
  const midMatrices = midBatch.instanceMatrix.array;
  const farMatrices = farBatch.instanceMatrix.array;
  let layoutSpecies: SpeciesId | undefined;
  let layoutPixelHeight = 0;
  let nearCount = 0;
  let visibleCount = 0;
  let nearTangramTriangles = 0;
  let farTangramTriangles = 0;
  let stripsTriangles = 0;
  let starTriangles = 0;
  let starNearTriangles = 0;
  let activeFarTriangles = 0;
  let forestCameraDirty = false;
  let forestPreparationMs = 0;
  let forestDraw: ForestDrawStats = { visibleTrees: 0, submittedTriangles: 0, activeTriangles: 0, midCount: 0, farCount: 0, drawCalls: 0, meanShadedPct: 0 };
  let view = selectViewTriangle(singleCamera.position);
  let cutoutRow = selectCutoutRow(view, singleCamera.position, singleCamera.position.length() / asset.radius);
  let area = computeCutoutAreaForTri(asset, cutoutRow);
  let diagnostics: ReturnType<typeof createDiagnostics> | undefined;
  let diagnosticsDirty = true;
  let benchmarkReport: BenchmarkReport | null = null;
  let benchmarkTask: Promise<BenchmarkReport> | undefined;
  let benchmarkAbort: AbortController | undefined;
  let benchmarkRunning = false;
  let benchmarkProgress = 0;
  let pendingResize = false;
  let lastFrameTime = 0;
  let forestFramesRemaining = 0;
  let liveMs = 0;
  let needsRender = true;
  let lastPublish = -Infinity;
  let lastPublishedQuads: number | undefined;
  let lastPublishedSingleTriangles: number | undefined;
  let frameRequest = 0;
  let disposed = false;
  const lifetime = new AbortController();
  const listeners = new Set<(snapshot: EngineSnapshot) => void>();
  const viewEye = new THREE.Vector3();
  const presetPosition = new THREE.Vector3();
  const forestKeys = new Set<string>();
  const forestVelocity = new THREE.Vector3();
  const forestTravel = new THREE.Vector3();
  const forestForward = new THREE.Vector3();

  function onSingleChange() {
    updateView();
    needsRender = true;
  }
  controls.addEventListener('change', onSingleChange);

  function onForestChange() {
    forestCameraDirty = true;
  }
  forestControls.addEventListener('change', onForestChange);

  function frameAsset() {
    const r = asset.radius;
    grid.position.y = asset.groundY + 0.002;
    shadowFloor.position.y = asset.groundY;
    sun.position.copy(uniforms.uSunDirection.value).multiplyScalar(r * 5);
    sun.shadow.camera.left = sun.shadow.camera.bottom = -2.35 * r;
    sun.shadow.camera.right = sun.shadow.camera.top = 2.35 * r;
    sun.shadow.camera.far = 12 * r;
    sun.shadow.camera.updateProjectionMatrix();
    controls.minDistance = r * 2.35;
    controls.maxDistance = r * 10;
    asset.meshGroup.traverse((object) => {
      if (object instanceof THREE.Mesh) object.castShadow = true;
    });
  }

  function prepareForest(camera: THREE.PerspectiveCamera) {
    camera.updateMatrixWorld();
    const pixelHeight = canvas.height;
    if (layoutSpecies === asset.species && layoutPixelHeight === pixelHeight
      && layoutView.equals(camera.matrixWorldInverse) && layoutProjection.equals(camera.projectionMatrix)) return;
    let forest = packedForests.get(asset.species);
    if (!forest) {
      forestLayout ??= createForestLayout();
      forest = packForest(forestLayout, asset);
      packedForests.set(asset.species, forest);
    }

    const started = performance.now();
    const { packed, chunks } = forest;
    const pixelScale = pixelHeight * camera.projectionMatrix.elements[5] * asset.cardHalfExtent;
    const eye = camera.position;
    const f32 = Math.fround;
    const eyeX = f32(eye.x), eyeY = f32(eye.y), eyeZ = f32(eye.z);
    const viewMatrix = camera.matrixWorldInverse.elements;
    const thresholds = hasMsaa ? getTangramThresholds() : null;
    const sampleGuard = sampleGuardFor(camera);
    cameraBackward.setFromMatrixColumn(camera.matrixWorld, 2);
    forestFrustum.setFromProjectionMatrix(projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    nearBins.fill(0);
    farBins.fill(0);
    nearCount = 0;
    let farCount = 0;
    nearTangramTriangles = 0;
    farTangramTriangles = 0;
    for (const { box, start, end } of chunks) {
      if (!forestFrustum.intersectsBox(box)) continue;
      for (let i = start; i < end; i += FOREST_STRIDE) {
        const x = packed[i + 12];
        const y = packed[i + 13];
        const z = packed[i + 14];
        treeSphere.center.set(x, y, z);
        treeSphere.radius = packed[i + 16];
        if (!forestFrustum.intersectsSphere(treeSphere)) continue;

        const scale = packed[i + 5];
        const depth = -(viewMatrix[2] * x + viewMatrix[6] * y + viewMatrix[10] * z + viewMatrix[14]);
        const mid = pixelScale * scale >= LOD_THRESHOLD_PX * Math.max(camera.near, depth);
        const c = packed[i];
        const s = packed[i + 8];
        const dx = eye.x - x;
        const height = eye.y - y;
        const dz = eye.z - z;
        const radius = scale * asset.radius;
        const gpuHeight = f32(eyeY - y);
        let row: number;
        if (gpuHeight < 0) {
          // Use the uploaded camera and instance matrix precision at perimeter seams.
          const gpuDX = f32(eyeX - x), gpuDZ = f32(eyeZ - z);
          const lx = f32(f32(c * gpuDX) - f32(s * gpuDZ));
          const lz = f32(f32(s * gpuDX) + f32(c * gpuDZ));
          row = horizonCutoutRow(lx, f32(gpuHeight * scale), lz, Math.hypot(gpuDX, gpuHeight, gpuDZ) / radius);
        } else {
          const lx = c * dx - s * dz;
          const ly = Math.max(0, height * scale);
          const lz = s * dx + c * dz;
          const sum = Math.abs(lx) + ly + Math.abs(lz);
          const gridU = sum ? (0.5 * ((lx + lz) / sum + 1)) * ATLAS_CELLS : ATLAS_CELLS;
          const gridV = sum ? (0.5 * ((lz - lx) / sum + 1)) * ATLAS_CELLS : ATLAS_CELLS;
          const distance = Math.hypot(dx, height, dz) / radius;
          row = distance < CUTOUT_NEAR - CUTOUT_VIEW_EPSILON ? CUTOUT_FALLBACK : cutoutRowAt(gridU * 2, gridV * 2, distance);
        }
        const rowThresholds = thresholds?.[row];
        if (rowThresholds?.length) {
          const collapsed = collapsedColorTips(rowThresholds, cardEye.set(dx, height, dz),
            asset.cardHalfExtent * scale, cameraBackward, sampleGuard);
          if (mid) nearTangramTriangles -= collapsed;
          else farTangramTriangles -= collapsed;
        }
        const matrices = mid ? midMatrices : farMatrices;
        const offset = (mid ? nearCount++ : farCount++) * 16;
        for (let column = 0; column < 16; column++) matrices[offset + column] = packed[i + column];
        (mid ? nearBins : farBins)[row]++;
      }
    }
    // Both LOD and full geometry submit the same ordered instance population.
    visibleCount = nearCount + farCount;
    midMatrices.set(farMatrices.subarray(0, farCount * 16), nearCount * 16);
    midBatch.instanceMatrix.clearUpdateRanges();
    farBatch.instanceMatrix.clearUpdateRanges();
    midBatch.instanceMatrix.addUpdateRange(0, visibleCount * 16);
    farBatch.instanceMatrix.addUpdateRange(0, farCount * 16);
    midBatch.instanceMatrix.needsUpdate = farBatch.instanceMatrix.needsUpdate = true;
    meanNear.fill(0);
    meanFar.fill(0);
    stripsTriangles = starTriangles = starNearTriangles = activeFarTriangles = 0;
    for (let i = 0; i <= CUTOUT_FALLBACK; i++) {
      const count = nearBins[i] + farBins[i];
      if (count === 0) continue;
      const activeTriangles = hasMsaa ? 2 * asset.cutoutRows[i].shapes.tangram.length : activeTrianglesForRow(asset, i, 'tangram');
      nearTangramTriangles += nearBins[i] * activeTriangles;
      farTangramTriangles += farBins[i] * activeTriangles;
      stripsTriangles += count * activeTrianglesForRow(asset, i, 'strips');
      const stars = activeTrianglesForRow(asset, i, 'star');
      starTriangles += count * stars;
      starNearTriangles += nearBins[i] * stars;
      activeFarTriangles += farBins[i] * activeTrianglesForRow(asset, i, 'far1');
      const cutoutArea = computeCutoutAreaForTri(asset, i);
      for (let method = 0; method < methods.length; method++) {
        const shaded = cutoutArea[AREA_KEY[methods[method]]];
        meanNear[method] += nearBins[i] * shaded;
        meanFar[method] += farBins[i] * shaded;
      }
    }
    layoutSpecies = asset.species;
    layoutPixelHeight = pixelHeight;
    layoutView.copy(camera.matrixWorldInverse);
    layoutProjection.copy(camera.projectionMatrix);
    forestPreparationMs = performance.now() - started;
  }

  function prepareMethod(id: ForestMethodId, tint: boolean): ForestDrawStats {
    const { method, lod } = FOREST_MODE[id];
    const index = methods.indexOf(method);
    const farIndex = methods.indexOf('far1');
    const midCount = lod ? nearCount : visibleCount;
    const farCount = visibleCount - midCount;
    const farTrianglesPerTree = farCount === activeFarTriangles ? 1 : 2;
    geometries.far1.setDrawRange(0, 3 * farTrianglesPerTree);
    const submittedTriangles = midCount * TRIANGLES[method] + farCount * farTrianglesPerTree;
    const activeTriangles = method === 'tangram'
      ? nearTangramTriangles + (lod ? activeFarTriangles : farTangramTriangles)
      : method === 'strips' ? stripsTriangles
      : method === 'star' ? (lod ? starNearTriangles + activeFarTriangles : starTriangles) : submittedTriangles;
    midBatch.geometry = geometries[method];
    midBatch.material = materials.get(method)!;
    midBatch.count = midCount;
    midBatch.visible = midCount > 0;
    farBatch.count = farCount;
    farBatch.visible = farCount > 0;
    uniforms.uLodTint.value.setHex(tint && lod ? 0x3fc7a2 : 0);
    farUniforms.uLodTint.value.setHex(tint && lod ? 0xf0ad51 : 0);
    return {
      visibleTrees: visibleCount,
      submittedTriangles, activeTriangles,
      midCount, farCount,
      drawCalls: Number(midCount > 0) + Number(farCount > 0),
      meanShadedPct: (meanNear[index] + meanFar[lod ? farIndex : index]) / Math.max(1, visibleCount),
    };
  }

  function renderForest(camera: THREE.PerspectiveCamera) {
    renderer.shadowMap.enabled = false;
    viewPosition.copy(camera.position);
    renderer.render(forestScene, camera);
  }

  function renderSingle() {
    viewPosition.copy(singleCamera.position);
    renderer.shadowMap.enabled = true;
    const method = state.singleMethod;
    hero.visible = method !== 'mesh';
    asset.meshGroup.visible = method === 'mesh';
    for (const [id, wire] of wires) wire.visible = state.wireframe && id === method;
    if (method !== 'mesh') {
      if (method === 'far1') geometries.far1.setDrawRange(0, 6);
      hero.geometry = geometries[method];
      hero.material = singleMaterials.get(method)!;
      hero.customDepthMaterial = depthMaterials.get(method)!;
    }
    renderer.render(singleScene, singleCamera);
  }

  function singleActiveTriangles() {
    const method = state.singleMethod;
    if (method === 'mesh') return asset.sourceTriangleCount;
    if (method !== 'tangram' || !hasMsaa) return activeTrianglesForRow(asset, cutoutRow, method);
    const count = 2 * asset.cutoutRows[cutoutRow].shapes.tangram.length;
    const thresholds = getTangramThresholds()[cutoutRow];
    if (thresholds.length === 0) return count;
    singleCamera.updateMatrixWorld();
    cameraBackward.setFromMatrixColumn(singleCamera.matrixWorld, 2);
    return count - collapsedColorTips(thresholds, singleCamera.position, asset.cardHalfExtent,
      cameraBackward, sampleGuardFor(singleCamera));
  }

  function getSnapshot(): EngineSnapshot {
    const activeTriangles = state.sceneMode === 'forest' ? forestDraw.activeTriangles : singleActiveTriangles();
    return {
      state: { ...state }, view, sourceTriangleCount: asset.sourceTriangleCount, activeTriangles,
      cutoutFallback: state.sceneMode === 'single' && state.singleMethod !== 'card' && state.singleMethod !== 'mesh'
        && (cutoutRow === CUTOUT_FALLBACK || !asset.cutoutRows[cutoutRow]?.valid),
      tangramActiveQuads: asset.cutoutRows[cutoutRow].shapes.tangram.length as EngineSnapshot['tangramActiveQuads'],
      currentShadedPct: area, meanAreaPct: asset.meanAreaPct, elevationCurve: asset.elevationCurve,
      coverage: asset.coverage, bakeMs: asset.bakeMs,
      lutBytes: {
        tangram: TANGRAM_LUT_WIDTH * CUTOUT_ROW_COUNT * 4, strips: STRIPS_LUT_WIDTH * CUTOUT_ROW_COUNT * 4,
        star: STAR_LUT_WIDTH * CUTOUT_ROW_COUNT * 4,
      },
      forestStats: {
        ...identity, treeCount: TREE_COUNT, visibleCount: forestDraw.visibleTrees, submittedTriangles: forestDraw.submittedTriangles,
        activeTriangles: forestDraw.activeTriangles,
        midCount: forestDraw.midCount, farCount: forestDraw.farCount, drawCalls: forestDraw.drawCalls,
        liveMs, timingKind: 'frame-interval',
      },
      benchmarkReport, benchmarkRunning, benchmarkProgress,
    };
  }

  function publish(now: number, immediate = false) {
    if (!immediate && now - lastPublish < NOTIFY_INTERVAL_MS) return;
    lastPublish = now;
    if (diagnosticsDirty && !benchmarkRunning) {
      const method: SingleMethodId = state.sceneMode === 'single' ? state.singleMethod : FOREST_MODE[state.forestMethod].method;
      const treeFill = diagnostics?.draw(asset, view, cutoutRow, state, method, viewEye, theme, language, uniforms.uAlphaToCoverage.value);
      if (treeFill !== undefined && state.sceneMode === 'single') area = { ...area, treeFill };
      diagnosticsDirty = false;
    }
    if (listeners.size) {
      const snapshot = getSnapshot();
      lastPublishedQuads = snapshot.tangramActiveQuads;
      if (snapshot.state.sceneMode === 'single') lastPublishedSingleTriangles = snapshot.activeTriangles;
      for (const listener of listeners) listener(snapshot);
    }
  }

  function updateView() {
    if (state.sceneMode === 'single') viewEye.copy(singleCamera.position);
    else viewEye.copy(forestCamera.position).sub(forestControls.target);
    view = selectViewTriangle(viewEye);
    cutoutRow = selectCutoutRow(view, viewEye, viewEye.length() / asset.radius);
    area = computeCutoutAreaForTri(asset, cutoutRow);
    diagnosticsDirty = true;
  }

  function updateTheme() {
    const background = theme === 'dark' ? 0x111622 : 0xf1f5f9;
    uniforms.uFogColor.value.setHex(background);
    singleScene.background = new THREE.Color(background);
    forestScene.background = singleScene.background;
    forestScene.fog!.color.copy(uniforms.uFogColor.value);
    grid.material.opacity = theme === 'dark' ? 0.23 : 0.29;
    shadowFloor.material.color.setHex(theme === 'dark' ? 0x04070c : 0x334155);
    shadowFloor.material.opacity = theme === 'dark' ? 0.37 : 0.24;
    for (const [method, wire] of wires) wire.material.uniforms.uWireColor.value.setHex(WIREFRAME_COLORS[theme][method]);
    diagnosticsDirty = true;
  }

  function synchronize() {
    if (disposed || benchmarkRunning) return;
    uniforms.uBlend.value = state.blend;
    uniforms.uParallax.value = state.parallax;
    controls.enabled = state.sceneMode === 'single';
    forestControls.enabled = state.sceneMode === 'forest';
    controls.autoRotate = state.spin && controls.enabled;
    if (state.sceneMode === 'forest') {
      prepareForest(forestCamera);
      forestDraw = prepareMethod(state.forestMethod, state.lodColorTint);
      forestFramesRemaining = FOREST_PREVIEW_FRAMES;
      lastFrameTime = liveMs = 0;
    } else {
      stopForestGlide();
    }
    updateView();
    needsRender = true;
    publish(performance.now(), true);
  }

  function resize() {
    if (disposed) return;
    if (benchmarkRunning) {
      pendingResize = true;
      return;
    }
    const { clientWidth, clientHeight } = container;
    const width = Math.max(1, clientWidth);
    const height = Math.max(1, clientHeight);
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.floor(width * ratio) || canvas.height !== Math.floor(height * ratio)) {
      renderer.setPixelRatio(ratio);
      renderer.setSize(width, height, false);
    }
    singleCamera.aspect = forestCamera.aspect = width / height;
    singleCamera.zoom = Math.min(1, singleCamera.aspect / 0.60);
    singleCamera.updateProjectionMatrix();
    forestCamera.updateProjectionMatrix();
    synchronize();
  }

  function stopForestGlide() {
    forestKeys.clear();
    forestVelocity.set(0, 0, 0);
  }

  function resetForestDamping() {
    forestControls.saveState();
    forestControls.enableDamping = false;
    forestControls.update();
    forestControls.reset();
    forestCamera.position.copy(forestControls.position0);
    forestControls.target.copy(forestControls.target0);
    forestCamera.lookAt(forestControls.target);
    forestControls.enableDamping = true;
    forestCameraDirty = false;
  }

  function matchesForestPreset(deg: ForestElevationPreset) {
    return state.forestElevationDeg === deg && forestControls.target.lengthSq() === 0
      && forestCamera.position.distanceToSquared(forestPresetPosition(presetPosition, deg)) < 1e-12;
  }

  function applyForestPreset(deg: ForestElevationPreset) {
    state.forestElevationDeg = deg;
    stopForestGlide();
    forestControls.target.set(0, 0, 0);
    forestPresetPosition(forestCamera.position, deg);
    resetForestDamping();
  }

  function setForestElevation(deg: ForestElevationPreset) {
    if (disposed || matchesForestPreset(deg)) return;
    applyForestPreset(deg);
    if (benchmarkAbort) cancelBenchmark();
    else synchronize();
  }

  function terrainMeshHeight(x: number, z: number) {
    const half = TERRAIN_SIZE / 2;
    if (Math.abs(x) > half || Math.abs(z) > half) return -Infinity;
    const step = TERRAIN_SIZE / TERRAIN_SEGMENTS;
    const stride = TERRAIN_SEGMENTS + 1;
    const nearestX = Math.round((x + half) / step);
    const nearestZ = Math.round((z + half) / step);
    const ix = Math.min(nearestX - Number(x < terrainPositions.getX(nearestX)), TERRAIN_SEGMENTS - 1);
    const iz = Math.min(nearestZ - Number(z < terrainPositions.getZ(nearestZ * stride)), TERRAIN_SEGMENTS - 1);
    const a = iz * stride + ix;
    const b = a + stride;
    const c = b + 1;
    const d = a + 1;
    const ax = terrainPositions.getX(a);
    const az = terrainPositions.getZ(a);
    const u = (x - ax) / (terrainPositions.getX(d) - ax);
    const v = (z - az) / (terrainPositions.getZ(b) - az);
    const by = terrainPositions.getY(b);
    const dy = terrainPositions.getY(d);
    // PlaneGeometry indexes each cell as (a, b, d) and (b, c, d).
    return u + v <= 1
      ? terrainPositions.getY(a) * (1 - u - v) + by * v + dy * u
      : terrainPositions.getY(c) * (u + v - 1) + by * (1 - u) + dy * (1 - v);
  }

  function updateForestCamera(delta: number) {
    forestControls.update(delta / 1000);
    const target = forestControls.target;
    const position = forestCamera.position;
    const forward = Number(forestKeys.has('w') || forestKeys.has('arrowup'))
      - Number(forestKeys.has('s') || forestKeys.has('arrowdown'));
    const right = Number(forestKeys.has('d') || forestKeys.has('arrowright'))
      - Number(forestKeys.has('a') || forestKeys.has('arrowleft'));
    if (forward || right || forestVelocity.lengthSq() > 0.01) {
      forestForward.subVectors(target, position).setY(0).normalize();
      forestTravel.set(
        forestForward.x * forward - forestForward.z * right, 0,
        forestForward.z * forward + forestForward.x * right,
      ).normalize().multiplyScalar(70);
      forestVelocity.lerp(forestTravel, 1 - Math.exp(-delta / 75));
      forestTravel.copy(forestVelocity).multiplyScalar(delta / 1000);
      target.add(forestTravel);
      position.add(forestTravel);
      if (forestTravel.lengthSq() > 0) forestCameraDirty = true;
    } else {
      forestVelocity.set(0, 0, 0);
    }

    if (!forestCameraDirty && state.forestElevationDeg !== null) return false;
    const x = THREE.MathUtils.clamp(target.x, -FOREST_TARGET_LIMIT, FOREST_TARGET_LIMIT);
    const z = THREE.MathUtils.clamp(target.z, -FOREST_TARGET_LIMIT, FOREST_TARGET_LIMIT);
    const ground = terrainHeight(x, z);
    const y = Math.abs(ground - target.y) < 0.002 ? ground : THREE.MathUtils.lerp(target.y, ground, 1 - Math.exp(-delta / 60));
    if (!forestCameraDirty && x === target.x && y === target.y && z === target.z) return false;
    position.x += x - target.x;
    position.z += z - target.z;
    const cameraGround = Math.max(terrainHeight(position.x, position.z), terrainMeshHeight(position.x, position.z));
    position.y = Math.max(position.y + y - target.y, cameraGround + 4.55);
    target.set(x, y, z);
    forestCamera.lookAt(target);
    forestCameraDirty = false;
    return true;
  }

  function frame(now: number) {
    if (disposed) return;
    frameRequest = requestAnimationFrame(frame);
    if (benchmarkRunning) return;
    const gap = lastFrameTime ? now - lastFrameTime : 0;
    const delta = gap <= 250 ? gap : 0;
    lastFrameTime = now;
    if (state.sceneMode === 'forest') {
      let leftPreset = false;
      if (updateForestCamera(delta)) {
        leftPreset = state.forestElevationDeg !== null;
        state.forestElevationDeg = null;
        prepareForest(forestCamera);
        forestDraw = prepareMethod(state.forestMethod, state.lodColorTint);
        updateView();
        forestFramesRemaining = FOREST_PREVIEW_FRAMES;
      }
      if (forestFramesRemaining > 0) {
        if (delta > 0) liveMs = liveMs ? liveMs * 0.9 + delta * 0.1 : delta;
        renderForest(forestCamera);
        forestFramesRemaining--;
      }
      publish(now, leftPreset || (diagnosticsDirty && asset.cutoutRows[cutoutRow].shapes.tangram.length !== lastPublishedQuads));
    } else {
      controls.update(delta / 1000);
      if (needsRender) renderSingle();
      if (diagnosticsDirty) {
        publish(now, asset.cutoutRows[cutoutRow].shapes.tangram.length !== lastPublishedQuads
          || singleActiveTriangles() !== lastPublishedSingleTriangles);
      }
    }
    needsRender = false;
  }

  const keyboardOrbit = new THREE.Spherical();
  const orbitOffset = new THREE.Vector3();
  function onViewportKey(event: KeyboardEvent) {
    const key = event.key.toLowerCase();
    if (forestControls.enabled && !benchmarkRunning && FOREST_KEYS.has(key) && !(event.ctrlKey || event.metaKey || event.altKey)) {
      event.preventDefault();
      forestKeys.add(key);
      return;
    }
    if (!controls.enabled || benchmarkRunning || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    keyboardOrbit.setFromVector3(orbitOffset.copy(singleCamera.position).sub(controls.target));
    if (event.key === 'ArrowLeft') keyboardOrbit.theta -= ANGLE(5);
    if (event.key === 'ArrowRight') keyboardOrbit.theta += ANGLE(5);
    if (event.key === 'ArrowUp') keyboardOrbit.phi -= ANGLE(5);
    if (event.key === 'ArrowDown') keyboardOrbit.phi += ANGLE(5);
    keyboardOrbit.phi = THREE.MathUtils.clamp(keyboardOrbit.phi, controls.minPolarAngle, controls.maxPolarAngle);
    singleCamera.position.setFromSpherical(keyboardOrbit).add(controls.target);
    controls.update();
  }
  function onViewportKeyUp(event: KeyboardEvent) {
    forestKeys.delete(event.key.toLowerCase());
  }
  canvas.addEventListener('keydown', onViewportKey);
  canvas.addEventListener('keyup', onViewportKeyUp);
  canvas.addEventListener('blur', stopForestGlide);

  function disposeAsset(value: TreeAsset) {
    for (const texture of [value.albedoAtlas, value.normalDepthAtlas, value.cutoutLut]) texture.dispose();
    value.meshGroup.traverse(object => {
      if (object instanceof THREE.Mesh) {
        object.geometry.dispose();
        for (const material of [object.material].flat()) material.dispose();
      }
    });
  }

  let speciesRequest = 0;
  const pendingAssets = new Map<SpeciesId, Promise<TreeAsset>>();
  async function setSpecies(species: SpeciesId) {
    const request = ++speciesRequest;
    if (disposed || species === asset.species) return;
    cancelBenchmark();
    let next = assets.get(species);
    if (!next) {
      let pending = pendingAssets.get(species);
      if (!pending) {
        pending = buildTreeAsset(renderer, species).then(value => {
          if (disposed) disposeAsset(value);
          else assets.set(species, value);
          return value;
        }).finally(() => pendingAssets.delete(species));
        pendingAssets.set(species, pending);
      }
      next = await pending;
    }
    if (disposed || request !== speciesRequest) return;
    cancelBenchmark();
    singleScene.remove(asset.meshGroup);
    const radiusRatio = next.radius / asset.radius;
    singleCamera.position.multiplyScalar(radiusRatio);
    controls.target.multiplyScalar(radiusRatio);
    asset = next;
    state.species = species;
    benchmarkReport = null;
    benchmarkProgress = 0;
    singleScene.add(asset.meshGroup);
    uniforms.uCardHalfExtent.value = asset.cardHalfExtent;
    for (const method of methods) {
      setImpostorBounds(geometries[method], asset.cardHalfExtent, method);
      setImpostorBounds(wires.get(method)!.geometry, asset.cardHalfExtent, method);
    }
    uniforms.uTreeRadius.value = asset.radius;
    uniforms.uCutoutLut.value = asset.cutoutLut;
    uniforms.uAlbedoAtlas.value = asset.albedoAtlas;
    uniforms.uNormalDepthAtlas.value = asset.normalDepthAtlas;
    frameAsset();
    synchronize();
  }

  function restoreAfterBenchmark() {
    benchmarkTask = undefined;
    benchmarkAbort = undefined;
    benchmarkRunning = false;
    lastFrameTime = 0;
    if (disposed) return;
    updateTheme();
    if (pendingResize) {
      pendingResize = false;
      resize();
    } else {
      synchronize();
    }
  }

  function cancelBenchmark() {
    if (!benchmarkAbort) return;
    benchmarkAbort.abort(new DOMException('The forest benchmark was cancelled.', 'AbortError'));
    benchmarkProgress = 0;
    restoreAfterBenchmark();
  }

  function runBenchmark(): Promise<BenchmarkReport> {
    if (disposed) return Promise.reject(lifetime.signal.reason);
    if (benchmarkTask) return benchmarkTask;
    const controller = new AbortController();
    benchmarkAbort = controller;
    const { blend, parallax } = state;
    const species = asset.species;
    benchmarkRunning = true;
    benchmarkProgress = 0;
    controls.enabled = false;
    forestControls.enabled = false;
    stopForestGlide();
    resetForestDamping();
    benchmarkCamera.copy(forestCamera);
    const pending = Promise.resolve().then(() => runForestBenchmark({
      renderer, species, treeCount: TREE_COUNT, lodThresholdPx: LOD_THRESHOLD_PX,
      blend, parallax, signal: controller.signal,
      prepareElevation(elevation) {
        forestPresetPosition(benchmarkCamera.position, elevation);
        benchmarkCamera.lookAt(0, 0, 0);
        prepareForest(benchmarkCamera);
      },
      prepareMethod: (method) => prepareMethod(method, false),
      render: () => renderForest(benchmarkCamera),
      onProgress(progress) {
        benchmarkProgress = progress;
        publish(performance.now(), progress === 0 || progress === 1);
      },
    }));
    benchmarkTask = pending.then((report) => {
      controller.signal.throwIfAborted();
      benchmarkReport = report;
      return report;
    }).finally(() => {
      if (benchmarkAbort === controller) restoreAfterBenchmark();
    });
    return benchmarkTask;
  }

  const debug = Object.freeze({
    get snapshot() { return structuredClone(getSnapshot()); },
    get forestPreparationMs() { return forestPreparationMs; },
    getSnapshot: () => structuredClone(getSnapshot()),
    runBenchmark,
    async setState(patch: Partial<EngineState>) {
      if (disposed) return;
      const { species, forestElevationDeg, ...changes } = patch;
      if ((changes.sceneMode !== undefined && changes.sceneMode !== state.sceneMode)
        || (changes.forestMethod !== undefined && changes.forestMethod !== state.forestMethod)
        || (forestElevationDeg !== undefined && forestElevationDeg !== state.forestElevationDeg)) cancelBenchmark();
      Object.assign(state, changes);
      if (forestElevationDeg === null) state.forestElevationDeg = null;
      else if (forestElevationDeg !== undefined && !matchesForestPreset(forestElevationDeg)) applyForestPreset(forestElevationDeg);
      if (species !== undefined) await setSpecies(species);
      synchronize();
    },
  });
  const debugWindow = window as Window & { __tangramDebug?: typeof debug };
  debugWindow.__tangramDebug = debug;

  frameAsset();
  updateTheme();
  resize();
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  frameRequest = requestAnimationFrame(frame);

  return {
    getState: () => ({ ...state }),
    getSnapshot,
    getActiveAsset: () => asset,
    setSceneMode(mode) {
      if (mode === state.sceneMode) return;
      liveMs = 0;
      state.sceneMode = mode;
      if (benchmarkAbort) cancelBenchmark();
      else synchronize();
    },
    setSpecies,
    setSingleMethod(method) { state.singleMethod = method; synchronize(); },
    setForestMethod(method) {
      if (method === state.forestMethod) return;
      state.forestMethod = method;
      if (benchmarkAbort) cancelBenchmark();
      else synchronize();
    },
    setToggle(key, value) { state[key] = value; synchronize(); },
    setForestElevation,
    setTheme(nextTheme) {
      theme = nextTheme;
      if (!benchmarkRunning) updateTheme();
      synchronize();
    },
    setLanguage(lang) {
      language = lang;
      canvas.setAttribute('aria-label', lang === 'fa' ? 'نمای سه‌بعدی درخت' : 'Tree viewport');
      diagnosticsDirty = true;
      publish(performance.now(), true);
    },
    runBenchmark,
    cancelBenchmark,
    attachDiagnostics(canvases) {
      diagnostics = createDiagnostics(canvases);
      diagnosticsDirty = true;
      publish(performance.now(), true);
    },
    resize,
    subscribe(listener) {
      if (disposed) return () => {};
      listeners.add(listener);
      listener(getSnapshot());
      return () => { listeners.delete(listener); };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      lifetime.abort(new DOMException('The tree engine was disposed.', 'AbortError'));
      cancelBenchmark();
      cancelAnimationFrame(frameRequest);
      observer.disconnect();
      controls.removeEventListener('change', onSingleChange);
      controls.dispose();
      forestControls.removeEventListener('change', onForestChange);
      forestControls.dispose();
      canvas.removeEventListener('keydown', onViewportKey);
      canvas.removeEventListener('keyup', onViewportKeyUp);
      canvas.removeEventListener('blur', stopForestGlide);
      listeners.clear();
      if (debugWindow.__tangramDebug === debug) Reflect.deleteProperty(debugWindow, '__tangramDebug');
      for (const value of assets.values()) disposeAsset(value);
      for (const wire of wires.values()) {
        wire.geometry.dispose();
        wire.material.dispose();
      }
      for (const geometry of Object.values(geometries)) geometry.dispose();
      for (const material of [...materials.values(), ...singleMaterials.values(), ...depthMaterials.values(), farMaterial]) material.dispose();
      for (const mesh of [terrain, grid, shadowFloor]) {
        mesh.geometry.dispose();
        mesh.material.dispose();
      }
      midBatch.dispose();
      farBatch.dispose();
      sun.shadow.dispose();
      renderer.dispose();
      canvas.remove();
    },
  };
}
