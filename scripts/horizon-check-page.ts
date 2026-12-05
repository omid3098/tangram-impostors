import * as THREE from 'three';
import { buildTreeAsset } from '../src/core/cutouts';
import { decodeTangramPolygons, decodeTangramTriangles } from '../src/core/cutout-layout';
import { cutoutRowAt, hemiOctaBasis, isHemiBasisRow, isHemiBasisSubTri, octUVToDir, selectCutoutRow, selectViewTriangle, uprightCardBasis } from '../src/core/octahedral';
import { ATLAS_CELLS, CUTOUT_CELLS, CUTOUT_FALLBACK, CUTOUT_LUT_WIDTH, CUTOUT_MIN_SIN, CUTOUT_TRI_COUNT, CUTOUT_UPPER_ROWS } from '../src/core/types';
import { createImpostorMaterial, createImpostorUniforms, createTangram6Geometry } from '../src/engine/shaders';
import { createEngine } from '../src/engine/scene';

async function replayGroundOrbit() {
  const host = document.createElement('div');
  document.body.append(host);
  const engine = await createEngine(host);
  const eye = new THREE.Vector3();
  const camera = THREE.PerspectiveCamera.prototype;
  const updateWorldMatrix = camera.updateWorldMatrix;
  // Capture the real orbit position before it is uploaded as a Float32 uniform.
  camera.updateWorldMatrix = function (this: THREE.PerspectiveCamera, parents, children) {
    if (this.fov === 36) eye.copy(this.position);
    updateWorldMatrix.call(this, parents, children);
  };
  try {
    const canvas = host.querySelector('canvas')!;
    for (const key of ['ArrowDown', 'ArrowDown', 'ArrowDown', 'ArrowDown', 'ArrowDown', 'ArrowRight', 'ArrowRight']) {
      canvas.dispatchEvent(new KeyboardEvent('keydown', { key, cancelable: true }));
    }
    return { eye, snapshot: engine.getSnapshot() };
  } finally {
    camera.updateWorldMatrix = updateWorldMatrix;
    engine.dispose();
    host.remove();
  }
}

function samePoint(a: readonly number[], b: readonly number[], tolerance = 2e-6) {
  return a.every((value, i) => Math.abs(value - b[i]) <= tolerance);
}

function sameTriangles(expected: number[][][], actual: number[][][]) {
  const unmatched = [...actual];
  for (const triangle of expected) {
    const index = unmatched.findIndex(candidate => triangle.every(point => candidate.some(vertex => samePoint(point, vertex))));
    if (index < 0) return false;
    unmatched.splice(index, 1);
  }
  return unmatched.length === 0;
}

async function horizonCheck() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const rendererLabel = gl.getParameter(debug?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
  const samples = gl.getParameter(gl.SAMPLES);
  const timings = [];
  const basisChecks = [];
  const diagonalChecks = [];
  let testedPairs = 0;
  let keyboard;
  const failures: object[] = [];
  for (const species of ['windswept', 'broadleaf', 'conifer'] as const) {
    const asset = await buildTreeAsset(renderer, species);
    const rows = asset.cutoutRows.slice(CUTOUT_UPPER_ROWS, CUTOUT_FALLBACK);
    timings.push({ species, validHorizonRows: rows.filter(row => row.valid).length,
      validRows: asset.cutoutRows.slice(0, CUTOUT_FALLBACK).filter(row => row.valid).length,
      maxTangramPct: Math.max(...rows.map(row => row.area.tangram6)),
      decodeMs: asset.cutoutDecodeMs, initMs: asset.cutoutInitMs, bakeMs: asset.bakeMs });

    const eye = new THREE.Vector3();
    const productionGeometry = createTangram6Geometry(asset.cardHalfExtent);
    const geometry = productionGeometry.index ? productionGeometry.toNonIndexed() : productionGeometry;
    if (geometry !== productionGeometry) productionGeometry.dispose();
    const vertexCount = geometry.getAttribute('position').count;
    const uniforms = createImpostorUniforms(asset, eye, false);
    const material = createImpostorMaterial('tangram', uniforms);
    const testGeometry = { value: false };
    material.uniforms.uTestGeometry = testGeometry;
    const endOfLookup = 'if (certified && pole) viewBasis(viewDir, right, up);';
    const project = 'gl_Position = projectionMatrix * viewPosition;';
    if (!material.vertexShader.includes(endOfLookup) || !material.vertexShader.includes(project)) throw Error('Cannot instrument the production cutout vertex shader');
    material.vertexShader = 'flat out vec4 testView;\nflat out float testBasis;\nuniform bool uTestGeometry;\n' + material.vertexShader
      .replace(endOfLookup, `${endOfLookup}
        int testTri = 2 * (cell.y * ${ATLAS_CELLS} + cell.x) + int(upper);
        testView = vec4(float(fallback ? ${CUTOUT_FALLBACK} : row), float(testTri), f);
        testBasis = float(int(certified && !fallback) * 2 + int(pole));`)
      .replace(project, `
        if (uTestGeometry) testView = vec4(point, testBasis);
        gl_Position = vec4(2.0 * (float(gl_VertexID) + 0.5) / ${vertexCount}.0 - 1.0, 0.0, 0.0, 1.0);
        gl_PointSize = 1.0;`);
    material.fragmentShader = 'flat in vec4 testView; out vec4 result; void main() { result = testView; }';
    const target = new THREE.WebGLRenderTarget(vertexCount, 1, { type: THREE.FloatType });
    // Each index of the actual triangle submission lands in its own pixel.
    const mesh = new THREE.Points(geometry, material);
    mesh.frustumCulled = false;
    const scene = new THREE.Scene();
    scene.add(mesh);
    const camera = new THREE.Camera();
    const pixels = new Float32Array(4);
    const vertices = new Float32Array(vertexCount * 4);
    function render(geometryPass: boolean) {
      testGeometry.value = geometryPass;
      renderer.setRenderTarget(target);
      renderer.render(scene, camera);
      renderer.readRenderTargetPixels(target, 0, 0, geometryPass ? vertexCount : 1, 1, geometryPass ? vertices : pixels);
    }
    function compare(context: object, expectedRow?: number) {
      const view = selectViewTriangle(eye);
      const row = selectCutoutRow(view, eye, eye.length() / asset.radius);
      const expected = [row, view.triIndex, view.gridU - view.cellX, view.gridV - view.cellY];
      render(false);
      if ((expectedRow !== undefined && row !== expectedRow)
        || pixels.some((value, i) => i < 2 ? value !== expected[i]
          : !Number.isFinite(value) || value < 0 || value > 1 || Math.abs(value - expected[i]) > 1e-6)) {
        failures.push({ ...context, expectedRow, expected, actual: [...pixels] });
      }
      testedPairs++;
      return row;
    }
    if (species === 'broadleaf') {
      const replay = await replayGroundOrbit();
      eye.copy(replay.eye);
      const row = compare({ orbit: 'ArrowDown × 5, ArrowRight × 2' }, 805);
      keyboard = {
        eye: eye.toArray(), azimuth: replay.snapshot.view.azimuthDeg, cpuRow: row, gpuRow: pixels[0],
        liveTangramPct: replay.snapshot.currentShadedPct.tangram6, gpuTangramPct: asset.cutoutRows[pixels[0]].area.tangram6,
      };
      for (const sign of [-1, 1]) {
        eye.x = eye.z + sign * 2 ** -48;
        if (Math.sign(eye.x - eye.z) !== sign || Math.fround(eye.x) !== Math.fround(eye.z)) {
          throw Error('Expected opposite Float64 sides of the same Float32 diagonal');
        }
        compare({ diagonalTie: sign, eye: eye.toArray() }, 805);
      }
    } else if (species === 'windswept') {
      for (const [x, z, farRow] of [
        [1, -2, 788], [2, 1, 802], [-1, 2, 821], [-2, -1, 835],
        [1, 0, 798], [0, 1, 825], [-1, 0, 839], [0, -1, 784],
      ]) {
        for (const sin of [-0.206, CUTOUT_MIN_SIN, -1e-6, 0, 1e-6]) {
          for (const distance of [2.34, 2.35, 5.99, 6]) {
            eye.set(x, 0, z).normalize().multiplyScalar(Math.sqrt(1 - sin ** 2)).setY(sin)
              .multiplyScalar(distance * asset.radius);
            const expectedRow = distance === 2.34 || sin < CUTOUT_MIN_SIN ? 896
              : sin < 0 ? farRow + (distance < 6 ? 56 : 0) : undefined;
            const row = compare({ x, z, sin, distance }, expectedRow);
            if (expectedRow === undefined && row >= CUTOUT_UPPER_ROWS) failures.push({ x, z, sin, distance, cpuRow: row });
            if (sin < 0 && (x === 0 || z === 0)) {
              const exactU = Number(x > 0 || z > 0), exactV = Number(x < 0 || z > 0);
              if (pixels[2] !== exactU || pixels[3] !== exactV) failures.push({ x, z, sin, distance, corner: [...pixels] });
            }
          }
        }
      }
      for (let edge = 0; edge < 4; edge++) {
        for (let k = 1; k < 14; k++) {
          for (const delta of [-1e-7, 0, 1e-7]) {
            const t = k / 14 + delta;
            const u = edge === 1 ? 1 : edge === 3 ? 0 : t;
            const v = edge === 0 ? 0 : edge === 2 ? 1 : t;
            eye.set(u - v, 0, u + v - 1).normalize().setY(-0.15).multiplyScalar(5 * asset.radius);
            compare({ edge, k, delta, eye: eye.toArray() });
          }
          const other = 14 - k;
          const [x, z] = [[k, -other], [other, k], [-other, k], [-k, -other]][edge];
          eye.set(x * 0.5, -0.75, z * 0.5);
          const tier = eye.length() < 6 * asset.radius ? 840 : 784;
          compare({ edge, k, exactEye: eye.toArray() }, tier + edge * 14 + k);
          const frac = pixels[2 + (edge & 1)];
          if (frac !== (k & 1) * 0.5) failures.push({ edge, k, exactEye: eye.toArray(), frac });
        }
      }
    }
    const bytes = asset.cutoutLut.image.data as Uint8Array;
    const stride = CUTOUT_LUT_WIDTH * 4;
    function checkGeometry(context: object, row: number, rowBytes: Uint8Array) {
      render(true);
      const gpuPole = (vertices[3] & 1) !== 0;
      const gpuCertified = (vertices[3] & 2) !== 0;
      const pole = isHemiBasisRow(row);
      const sub = row % CUTOUT_TRI_COUNT;
      const subPole = row < CUTOUT_UPPER_ROWS && isHemiBasisSubTri((sub >> 1) % CUTOUT_CELLS, Math.floor((sub >> 1) / CUTOUT_CELLS), Boolean(sub & 1));
      const direction = eye.clone().setY(Math.max(eye.y, 0)).normalize();
      const { right, up } = pole ? hemiOctaBasis(direction) : uprightCardBasis(direction);
      const expected = decodeTangramTriangles(rowBytes).map(triangle => triangle.map(([x, y]) =>
        right.clone().multiplyScalar(2 * x - 1).addScaledVector(up, 2 * y - 1).toArray()));
      const actual = [];
      for (let i = 0; i < vertices.length; i += 12) {
        const [a, b, c] = [i, i + 4, i + 8].map(start => new THREE.Vector3().fromArray(vertices, start));
        if (b.clone().sub(a).cross(c.clone().sub(a)).lengthSq() > 1e-14) actual.push([a.toArray(), b.toArray(), c.toArray()]);
      }
      if (!asset.cutoutRows[row]?.valid || !gpuCertified || gpuPole !== pole || pole !== subPole
        || vertices.some((value, index) => !Number.isFinite(value) || (index % 4 === 3 && value !== vertices[3]))
        || !sameTriangles(expected, actual)) {
        failures.push({ ...context, row, pole, subPole, gpuPole, gpuCertified, expected, actual });
      }
      return { gpuPole, gpuCertified, triangleCount: actual.length };
    }

    for (const distance of [4, 8]) {
      for (const dy of [-1e-3, -1e-5, -1e-7, 0, 1e-7, 1e-5, 1e-3]) {
        const direction = [-2, 4 + dy, -1] as const;
        eye.set(...direction).setLength(distance * asset.radius);
        const view = selectViewTriangle(eye);
        const cpuRow = selectCutoutRow(view, eye, distance);
        const context = { species, direction, distance, cpuRow };
        render(false);
        const [row, tri, fx, fy] = pixels;
        const u = (tri >> 1) % ATLAS_CELLS + fx, v = Math.floor((tri >> 1) / ATLAS_CELLS) + fy;
        // Float32 can select an adjacent subrow at the grid crossing. Check geometry against the fetched row.
        if (!samePoint([u, v], [view.gridU, view.gridV]) || row !== cutoutRowAt(2 * u, 2 * v, distance)
          || (Math.abs(dy) >= 1e-5 && row !== cpuRow)) failures.push({ ...context, gpuView: [...pixels] });
        basisChecks.push({ ...context, gpuRow: row, cpuPole: isHemiBasisRow(cpuRow),
          ...checkGeometry(context, row, bytes.subarray(row * stride, (row + 1) * stride)) });
      }
    }

    // Patch one certified texel row so the GPU and CPU must choose the diagonal from raw bytes.
    eye.copy(octUVToDir(8.67 / CUTOUT_CELLS, 7.33 / CUTOUT_CELLS)).setLength(8 * asset.radius);
    const row = selectCutoutRow(selectViewTriangle(eye), eye, 8);
    const texture = asset.cutoutLut.clone();
    const patched = bytes.slice();
    texture.source = new THREE.Source({ ...asset.cutoutLut.image, data: patched });
    material.uniforms.uCutoutLut.value = texture;
    for (const [ends, diagonal] of [
      [[55, 145, 56, 144], [0, 2]], [[55, 145, 57, 144], [1, 3]], [[55, 145, 54, 144], [0, 2]],
    ] as const) {
      const rowBytes = patched.subarray(row * stride, (row + 1) * stride);
      rowBytes.set([64, 144, 144, 255, ...ends, 0, 0, 0, 0, 0, 0, 0, 0]);
      texture.needsUpdate = true;
      const polygon = decodeTangramPolygons(rowBytes)[0];
      const triangles = decodeTangramTriangles(rowBytes);
      const shared = triangles[0]?.filter(point => triangles[1]?.some(vertex => samePoint(point, vertex)));
      const context = { species, ends, diagonal };
      if (triangles.length !== 2 || !shared || shared.length !== 2
        || !diagonal.every(index => shared.some(point => samePoint(point, polygon[index])))) failures.push({ ...context, polygon, triangles });
      render(false);
      if (pixels[0] !== row) failures.push({ ...context, expectedRow: row, gpuView: [...pixels] });
      diagonalChecks.push({ ...context, ...checkGeometry(context, row, rowBytes) });
    }
    texture.dispose();
    geometry.dispose();
    material.dispose();
    renderer.setRenderTarget(null);
    target.dispose();
    for (const texture of [asset.albedoAtlas, asset.normalDepthAtlas, asset.cutoutLut]) texture.dispose();
    asset.meshGroup.traverse(object => {
      if (!(object instanceof THREE.Mesh)) return;
      object.geometry.dispose();
      for (const material of [object.material].flat()) material.dispose();
    });
  }
  renderer.dispose();
  return { rendererLabel, samples, timings, testedPairs, failures, keyboard, basisChecks, diagonalChecks };
}

Object.assign(window, { horizonCheck });
