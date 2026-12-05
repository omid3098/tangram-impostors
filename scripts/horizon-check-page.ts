import * as THREE from 'three';
import { buildTreeAsset } from '../src/core/cutouts';
import { decodeGuardedTriangle, effectiveTangram, guardToBin, triangleMinAngleDeg, type CutoutTriangle } from '../src/core/cutout-layout';
import { isHemiBasisTangramRow, octUVToDir, selectTangramRow, selectViewTriangle, tangramHorizonRowSegment, tangramRowView } from '../src/core/octahedral';
import {
  CUTOUT_CELLS, CUTOUT_MIN_SIN, CUTOUT_SEAM_PAD, CUTOUT_SUBDIV, LEGACY_TOTAL_ROWS, MAX_CERTIFIED_CARD_GUARD,
  TANGRAM_HORIZON_ROWS_PER_TIER, TANGRAM_TOTAL_ROWS, TANGRAM_UPPER_ROWS,
} from '../src/core/types';
import { createImpostorMaterial, createImpostorUniforms, createTangram6Geometry } from '../src/engine/shaders';
import { direction, frozenPose, modes } from './cutout-holdout';

const project = 'gl_Position = projectionMatrix * viewPosition;';
export const overLimitGuard = Math.fround(MAX_CERTIFIED_CARD_GUARD + 1e-4);
const card: CutoutTriangle[] = [[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]];

export function signedTriangleArea([a, b, c]: CutoutTriangle) {
  return ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
}

export function rendererIdentity(renderer: THREE.WebGLRenderer) {
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  return {
    rendererLabel: String(gl.getParameter(debug?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER)),
    samples: Number(gl.getParameter(gl.SAMPLES)),
  };
}

export function createVertexProbe(renderer: THREE.WebGLRenderer, source: THREE.BufferGeometry, production: THREE.ShaderMaterial,
  instance?: THREE.Matrix4, legacy = false) {
  const submitted = source.index ? source.toNonIndexed() : source.clone();
  const count = submitted.getAttribute('position').count;
  const geometry = new THREE.BufferGeometry();
  // An isolated draw uses points. An instanced draw repeats each logical vertex across
  // a one-pixel triangle, so the real USE_INSTANCING path reads the supplied matrix.
  for (const [name, attr] of Object.entries(submitted.attributes)) {
    const repeats = instance && !(attr instanceof THREE.InstancedBufferAttribute) ? 3 : 1;
    const values = Array.from({ length: attr.count * attr.itemSize * repeats },
      (_, i) => attr.array[Math.floor(i / (attr.itemSize * repeats)) * attr.itemSize + i % attr.itemSize]);
    geometry.setAttribute(name, attr instanceof THREE.InstancedBufferAttribute
      ? new THREE.InstancedBufferAttribute(new Float32Array(values), attr.itemSize)
      : new THREE.Float32BufferAttribute(values, attr.itemSize));
  }
  submitted.dispose();
  const target = new THREE.WebGLRenderTarget(count, 1, { type: THREE.FloatType, depthBuffer: false });
  if (!renderer.getContext().getExtension('EXT_color_buffer_float')) throw Error('Float vertex readback is unavailable');
  const material = production.clone();
  material.uniforms = { ...production.uniforms, uReadSelection: { value: false } };
  material.defines = { ...production.defines, ...(legacy ? {} : { TANGRAM_PROBE: 1 }) };
  material.alphaToCoverage = false;
  material.depthTest = material.depthWrite = false;
  material.blending = THREE.NoBlending;
  if (!material.vertexShader.includes(project)) throw Error('Production vertex projection changed');
  if (legacy) material.vertexShader = 'out vec4 vTangramProbe;\n' + material.vertexShader;
  const pixel = instance ? 'float(gl_VertexID / 3)' : 'float(gl_VertexID)';
  const offset = instance
    ? 'vec2(gl_VertexID % 3 == 0 ? -0.49 : gl_VertexID % 3 == 1 ? 0.49 : 0.0, gl_VertexID % 3 == 2 ? 0.98 : -0.98)'
    : 'vec2(0.0)';
  material.vertexShader = material.vertexShader.replace(project, `
    ${legacy ? 'vTangramProbe = vec4(uv, 0.0, float(certified && !fallback));' : ''}
    vec2 shift = ${offset};
    gl_Position = vec4(2.0 * (${pixel} + 0.5 + shift.x) / ${count}.0 - 1.0, shift.y, 0.0, 1.0);
    gl_PointSize = 1.0;`);
  material.fragmentShader = legacy
    ? 'in vec4 vTangramProbe; out vec4 result; void main() { result = vTangramProbe; }'
    : 'uniform bool uReadSelection; in vec4 vTangramProbe; in vec4 vTangramSelection; out vec4 result;'
      + 'void main() { result = uReadSelection ? vTangramSelection : vTangramProbe; }';
  const mesh = instance ? new THREE.InstancedMesh(geometry, material, 1) : new THREE.Points(geometry, material);
  if (mesh instanceof THREE.InstancedMesh) mesh.setMatrixAt(0, instance!);
  mesh.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(mesh);
  const pixels = new Float32Array(count * 4);
  return {
    read(camera: THREE.Camera, selection = false) {
      // The supplied production uniforms already contain the guard and viewport from
      // the real four-sample draw, or the prescribed guard for the selector check.
      material.uniforms.uReadSelection.value = selection;
      renderer.setRenderTarget(target);
      renderer.render(scene, camera);
      renderer.readRenderTargetPixels(target, 0, 0, count, 1, pixels);
      if (pixels.some(value => !Number.isFinite(value))) throw Error('Non-finite GPU probe readback');
      return Array.from({ length: count }, (_, i) => Array.from(pixels.subarray(i * 4, i * 4 + 4)));
    },
    dispose() {
      renderer.setRenderTarget(null);
      if (mesh instanceof THREE.InstancedMesh) mesh.dispose();
      material.dispose();
      geometry.dispose();
      target.dispose();
    },
  };
}

export function disposeAsset(asset: Awaited<ReturnType<typeof buildTreeAsset>>) {
  for (const texture of [asset.albedoAtlas, asset.normalDepthAtlas, asset.cutoutLut, asset.tangramLut]) texture?.dispose();
  asset.meshGroup.traverse(object => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh) return;
    mesh.geometry.dispose();
    for (const material of [mesh.material].flat()) material.dispose();
  });
}

export function selectionCases(nearSplitR?: number) {
  const cases: { name: string; dir: THREE.Vector3; distance: number; expectedRow?: number }[] = [];
  for (const distance of [2.349, 2.35, 2.351, ...(nearSplitR ? [nearSplitR - 0.001, nearSplitR, nearSplitR + 0.001] : []), 5.999, 6, 6.001]) {
    for (const elevation of [18, 0, -1e-5, -11.85, 85]) cases.push({ name: 'distance and signed horizon', dir: direction(37, elevation), distance });
  }
  for (const distance of [4, 8]) {
    for (const elevation of [8, 45, 70, 85]) for (const azimuth of [11.7, 44.9999, 45, 45.0001, 97.3, 227.6]) {
      cases.push({ name: 'upper/diagonal', dir: direction(azimuth, elevation), distance });
    }
    for (const sin of [CUTOUT_MIN_SIN - 1e-4, CUTOUT_MIN_SIN, CUTOUT_MIN_SIN + 1e-4]) {
      cases.push({ name: 'horizon limit', dir: direction(37, THREE.MathUtils.radToDeg(Math.asin(sin))), distance });
    }
  }
  for (let i = 0; i < TANGRAM_HORIZON_ROWS_PER_TIER; i++) {
    const { start, end } = tangramHorizonRowSegment(TANGRAM_UPPER_ROWS + i);
    for (const [t, distance] of [[0, 4], [0.00001, 8], [0.5, 4], [0.99999, 8]]) {
      const { x: u, y: v } = start.clone().lerp(end, t);
      cases.push({ name: 'horizon segment seam', dir: new THREE.Vector3(u - v, -0.09, u + v - 1).normalize(), distance });
    }
  }
  const parents = new Map<number, number[]>();
  for (let row = 0; row < TANGRAM_UPPER_ROWS; row++) if (isHemiBasisTangramRow(row)) {
    const { legacyRowIndex } = selectTangramRow(rowDirection(row).toArray(), row < TANGRAM_UPPER_ROWS / 2 ? 8 : 4);
    const children = parents.get(legacyRowIndex) ?? [];
    children.push(row);
    parents.set(legacyRowIndex, children);
  }
  const edgeCases = [...parents.values()].slice(0, 14).flat();
  if (edgeCases.length !== 56) throw Error(`Expected 56 pole cases, found ${edgeCases.length}`);
  for (const row of edgeCases) {
    cases.push({ name: 'pole row', dir: rowDirection(row), distance: row < TANGRAM_UPPER_ROWS / 2 ? 8 : 4, expectedRow: row });
  }
  for (const distance of [4, 8]) cases.push({ name: 'exact pole', dir: new THREE.Vector3(0, 1, 0), distance });
  cases.push({ name: 'frozen Broadleaf row', dir: new THREE.Vector3(...frozenPose.dir), distance: 1 / frozenPose.invDist, expectedRow: nearSplitR && 1 / frozenPose.invDist < nearSplitR ? 4186 : frozenPose.row });
  return cases;
}

function rowDirection(row: number) {
  const { vertices } = tangramRowView(row);
  return octUVToDir(vertices.reduce((sum, p) => sum + p[0], 0) / (3 * CUTOUT_CELLS),
    vertices.reduce((sum, p) => sum + p[1], 0) / (3 * CUTOUT_CELLS));
}

async function horizonCheck() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  const identity = rendererIdentity(renderer);
  const failures: object[] = [];
  const timings = [];
  let testedPairs = 0, poleCasesPerSpecies = 0, inactiveSlots = 0;
  let minAngle = Infinity, maxUvError = 0;
  try {
    for (const species of ['broadleaf', 'conifer', 'windswept'] as const) {
      const asset = await buildTreeAsset(renderer, species);
      const requiredCases = selectionCases(asset.nearSplitR);
      const eye = new THREE.Vector3();
      const uniforms = createImpostorUniforms(asset, eye, false);
      const guard = { value: 0 };
      const material = createImpostorMaterial('tangram', uniforms, undefined, guard);
      const geometry = createTangram6Geometry(asset.cardHalfExtent);
      const probe = createVertexProbe(renderer, geometry, material);
      const camera = new THREE.Camera();
      const invalid = { ...asset.tangramRows[0], valid: false };
      let poleCases = 0;
      function check(pose: typeof requiredCases[number], mode: typeof modes[number], cardGuard: number) {
        eye.copy(pose.dir).multiplyScalar(pose.distance * asset.radius);
        const upload = eye.clone().set(Math.fround(eye.x), Math.fround(eye.y), Math.fround(eye.z));
        const { rowIndex } = selectTangramRow(upload.toArray(), upload.length() / asset.radius, asset.nearSplitR);
        const view = selectViewTriangle(upload, CUTOUT_SUBDIV);
        const row = asset.tangramRows[rowIndex] ?? invalid;
        const effective = effectiveTangram(row, rowIndex, { ...mode, cardGuard, validAsset: asset.tangramAssetValid,
          rowCount: asset.tangramRows.length, inDomain: rowIndex < asset.tangramRows.length });
        if (rowIndex < asset.tangramRows.length && mode.blend && mode.parallax && cardGuard <= MAX_CERTIFIED_CARD_GUARD
          && effective.useCardFallback) throw Error(`${species} row ${rowIndex} failed the valid-certificate probe`);
        uniforms.uBlend.value = mode.blend;
        uniforms.uParallax.value = mode.parallax;
        guard.value = cardGuard;
        const vertices = probe.read(camera);
        const selection = probe.read(camera, true)[0];
        const expected = [Number(!effective.useCardFallback && isHemiBasisTangramRow(rowIndex, asset.nearSplitR)),
          view.triIndex, view.gridU - view.cellX, view.gridV - view.cellY];
        function fail(reason: string, context: object) {
          if (failures.length < 50) failures.push({ species, case: pose.name, dir: pose.dir.toArray(), distance: pose.distance,
            mode, cardGuard, reason, ...context });
        }
        if (pose.expectedRow !== undefined && pose.expectedRow !== rowIndex) fail('fixture row', { rowIndex, expectedRow: pose.expectedRow });
        if (selection.some((value, i) => Math.abs(value - expected[i]) > (i < 2 ? 0 : 1e-6))) fail('selection', { expected, selection });
        for (let i = 0; i < 6; i++) {
          const points = vertices.slice(i * 3, i * 3 + 3);
          if (points.some(([, , actualRow, count]) => actualRow !== rowIndex || count !== effective.activeTriangles)) {
            fail('row or active count', { rowIndex, active: effective.activeTriangles, i, points });
          }
          if (i >= effective.activeTriangles) {
            if (points.some(([u, v]) => u !== 0 || v !== 0)) fail('inactive slot did not collapse', { i, points });
            inactiveSlots++;
            continue;
          }
          const triangle = points.map(([u, v]) => [u, v]) as CutoutTriangle;
          const expectedTriangle = effective.useCardFallback ? card[i]
            : decodeGuardedTriangle(row, i, guardToBin(Math.max(cardGuard, CUTOUT_SEAM_PAD)))!;
          const angle = triangleMinAngleDeg(triangle);
          minAngle = Math.min(minAngle, angle);
          const error = Math.max(...triangle.flatMap((p, j) => p.map((c, k) => Math.abs(c - expectedTriangle[j][k]))));
          maxUvError = Math.max(maxUvError, error);
          if (error > 1e-5 || signedTriangleArea(triangle) <= 0 || !(angle >= 15)) {
            fail('vertex decode, winding, or angle', { i, error, angle, triangle, expectedTriangle });
          }
        }
        testedPairs++;
      }
      try {
        for (const pose of requiredCases) {
          check(pose, modes[0], 0);
          if (pose.name === 'pole row') poleCases++;
        }
        for (const pose of requiredCases.filter(item => ['exact pole', 'frozen Broadleaf row'].includes(item.name))) {
          for (const mode of modes) for (const cardGuard of [0.012, MAX_CERTIFIED_CARD_GUARD, overLimitGuard]) check(pose, mode, cardGuard);
        }
        poleCasesPerSpecies = poleCases;
        timings.push({ species, nearSplitR: asset.nearSplitR, poleCases, tangramRows: asset.tangramRows.length, legacyRows: asset.cutoutRows.length - 1,
          validTangramRows: asset.tangramRows.filter(row => row.valid).length,
          validLegacyRows: asset.cutoutRows.slice(0, LEGACY_TOTAL_ROWS).filter(row => row.valid).length,
          minBakedAngle: Math.min(...asset.tangramRows.filter(row => row.valid).map(row => row.minAngleDeg)),
          decodeMs: asset.cutoutDecodeMs, initMs: asset.cutoutInitMs, bakeMs: asset.bakeMs });
      } finally {
        probe.dispose();
        geometry.dispose();
        material.dispose();
        disposeAsset(asset);
      }
    }
    return { ...identity, testedPairs, poleCasesPerSpecies, inactiveSlots, minAngle, maxUvError, timings, failures };
  } finally {
    renderer.dispose();
  }
}

Object.assign(window, { horizonCheck });
