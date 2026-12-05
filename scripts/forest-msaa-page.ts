import * as THREE from 'three';
import { buildTreeAsset } from '../src/core/cutouts';
import { selectCutoutRow, selectViewTriangle, uprightCardBasis } from '../src/core/octahedral';
import type { SpeciesId, TreeAsset } from '../src/core/types';
import { createForestLayout, forestPresetPosition, packForest } from '../src/engine/scene';
import {
  createCard2Geometry, createFar1Geometry, createImpostorMaterial, createImpostorUniforms,
  createStar16Geometry, createStrips16Geometry, createTangram6Geometry,
} from '../src/engine/shaders';

const methods = {
  tangram: createTangram6Geometry, far1: createFar1Geometry,
  star: createStar16Geometry, strips: createStrips16Geometry,
};
type Method = keyof typeof methods;
type Tree = { matrix: THREE.Matrix4; instance: number; cutoutRow: number; box: THREE.Box2 };

// Tile exclusion is conservative: no other tree in a batch can erase a reference sample.
function batches(trees: Tree[], width: number, height: number) {
  const tileSize = 12;
  const cols = Math.ceil(width / tileSize);
  const groups: { trees: Tree[]; used: Uint8Array }[] = [];
  for (const tree of trees) {
    const cells: number[] = [];
    for (let y = Math.floor(tree.box.min.y / tileSize); y <= Math.floor(tree.box.max.y / tileSize); y++) {
      for (let x = Math.floor(tree.box.min.x / tileSize); x <= Math.floor(tree.box.max.x / tileSize); x++) {
        cells.push(y * cols + x);
      }
    }
    let group = groups.find(item => cells.every(cell => !item.used[cell]));
    if (!group) {
      group = { trees: [], used: new Uint8Array(cols * Math.ceil(height / tileSize)) };
      groups.push(group);
    }
    group.trees.push(tree);
    for (const cell of cells) group.used[cell] = 1;
  }
  return groups.map(group => group.trees);
}

function visibleTrees(asset: TreeAsset, packed: Float32Array, camera: THREE.PerspectiveCamera, width: number, height: number) {
  const trees: Tree[] = [];
  const center = new THREE.Vector3(), localEye = new THREE.Vector3();
  const direction = new THREE.Vector3(), p = new THREE.Vector3();
  const inverse = new THREE.Matrix4();
  const screen = new THREE.Vector2();
  const limits = new THREE.Box2(new THREE.Vector2(), new THREE.Vector2(width - 1, height - 1));
  for (let i = 0; i < packed.length; i += 17) {
    const matrix = new THREE.Matrix4().fromArray(packed, i);
    center.setFromMatrixPosition(matrix);
    const extent = packed[i + 5] * asset.cardHalfExtent;
    direction.subVectors(camera.position, center).setY(Math.max(camera.position.y - center.y, 0)).normalize();
    if (!direction.lengthSq()) direction.set(0, 0, 1);
    const { right, up } = uprightCardBasis(direction);
    const box = new THREE.Box2();
    let behind = 0, beyondFar = 0;
    for (const x of [-extent, extent]) for (const y of [-extent, extent]) {
      p.copy(center).addScaledVector(right, x).addScaledVector(up, y).applyMatrix4(camera.matrixWorldInverse);
      if (p.z >= -camera.near) behind++;
      if (p.z < -camera.far) beyondFar++;
      p.applyMatrix4(camera.projectionMatrix);
      box.expandByPoint(screen.set((p.x + 1) * width / 2, (p.y + 1) * height / 2));
    }
    if (behind === 4 || beyondFar === 4) continue;
    if (behind) box.copy(limits);
    box.min.addScalar(-2).floor();
    box.max.addScalar(2).ceil();
    box.intersect(limits);
    if (box.isEmpty()) continue;
    localEye.copy(camera.position).applyMatrix4(inverse.copy(matrix).invert());
    const cutoutRow = selectCutoutRow(selectViewTriangle(localEye), localEye, localEye.length() / asset.radius);
    trees.push({ matrix, instance: i / 17, cutoutRow, box });
  }
  return trees;
}

function instrumentLookup(material: THREE.ShaderMaterial, declarations: string, probe: string) {
  const endOfLookup = 'if (certified && pole) viewBasis(viewDir, right, up);';
  if (!material.vertexShader.includes(endOfLookup)) throw Error('Cannot instrument the production cutout lookup');
  material.vertexShader = `${declarations}\n` + material.vertexShader.replace(endOfLookup, `${probe}\n${endOfLookup}`);
}

function readGpuRows(renderer: THREE.WebGLRenderer, asset: TreeAsset, camera: THREE.PerspectiveCamera, trees: Tree[]) {
  const width = Math.min(trees.length, 256), height = Math.ceil(trees.length / width);
  const target = new THREE.WebGLRenderTarget(width, height, { type: THREE.FloatType, depthBuffer: false });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(9), 3));
  geometry.setAttribute('aPatchCorner', new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 2], 2));
  const material = createImpostorMaterial('tangram', createImpostorUniforms(asset, camera.position, false));
  instrumentLookup(material, 'flat out vec2 harnessRow;', 'harnessRow = vec2(float(row + 1), float(int(!fallback && certified)));');
  const project = 'gl_Position = projectionMatrix * viewPosition;';
  if (!material.vertexShader.includes(project)) throw Error('Cannot instrument the production cutout projection');
  // Give each instance its own pixel even if the fetched geometry falls back or never covers a visible sample.
  material.vertexShader = material.vertexShader.replace(project, `
    vec2 pixel = vec2(float(gl_InstanceID % ${width}), float(gl_InstanceID / ${width})) + 0.5;
    vec2 corner = gl_VertexID == 0 ? vec2(-0.49, -0.49) : gl_VertexID == 1 ? vec2(0.49, -0.49) : vec2(0.0, 0.49);
    gl_Position = vec4((pixel + corner) * vec2(${2 / width}, ${2 / height}) - 1.0, 0.0, 1.0);`);
  material.fragmentShader = 'flat in vec2 harnessRow; out vec4 result; void main() { result = vec4(harnessRow, 0.0, 1.0); }';
  const mesh = new THREE.InstancedMesh(geometry, material, trees.length);
  trees.forEach(({ matrix }, i) => mesh.setMatrixAt(i, matrix));
  mesh.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(mesh);
  const pixels = new Float32Array(width * height * 4);
  try {
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    return trees.map((tree, i) => ({
      instance: tree.instance, cutoutRow: tree.cutoutRow, gpuRow: pixels[i * 4] - 1,
      gpuCertified: pixels[i * 4 + 1] === 1,
    }));
  } finally {
    renderer.setRenderTarget(null);
    target.dispose();
    geometry.dispose();
    material.dispose();
    mesh.dispose();
  }
}

function replayView(renderer: THREE.WebGLRenderer, asset: TreeAsset, packed: Float32Array, width: number, height: number) {
  const camera = new THREE.PerspectiveCamera(40, width / height, 0.5, 1250);
  forestPresetPosition(camera.position, 8);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  const trees = visibleTrees(asset, packed, camera, width, height);
  if (!trees.length) throw Error(`No visible trees at ${width}×${height}`);
  const gpuRows = readGpuRows(renderer, asset, camera, trees);
  const fallback = gpuRows.filter(({ cutoutRow, gpuRow, gpuCertified }) =>
    !asset.cutoutRows[cutoutRow]?.valid || !asset.cutoutRows[gpuRow]?.valid || !gpuCertified);
  const groups = batches(trees, width, height);
  const target = new THREE.WebGLRenderTarget(width, height, { samples: 4, depthBuffer: false });
  const scene = new THREE.Scene();
  const uniforms = createImpostorUniforms(asset, camera.position, true);
  const capacity = Math.max(...groups.map(group => group.length));
  function makeMesh(method: Method | 'card', black: boolean) {
    const geometry = (method === 'card' ? createCard2Geometry : methods[method])(asset.cardHalfExtent);
    const material = createImpostorMaterial(method, uniforms);
    material.depthTest = material.depthWrite = false;
    material.blending = THREE.NoBlending;
    // Keep the production alpha-to-coverage mask and modify only RGB.
    material.fragmentShader = material.fragmentShader.replace(/}\s*$/, `outColor.rgb = vec3(${black ? '0.0' : '1.0, 0.0, 0.0'});\n}`);
    if (method !== 'card') {
      instrumentLookup(material, 'flat out int harnessCertified;', 'harnessCertified = !fallback && certified ? 1 : 0;');
      material.fragmentShader = 'flat in int harnessCertified;\n' + material.fragmentShader.replace('void main() {',
        'void main() {\n  if (harnessCertified == 0) discard;');
    }
    const mesh = new THREE.InstancedMesh(geometry, material, capacity);
    mesh.frustumCulled = false;
    mesh.renderOrder = black ? 1 : 0;
    return mesh;
  }
  const reference = makeMesh('card', false);
  const control = makeMesh('card', true);
  const names = Object.keys(methods) as Method[];
  const candidates = names.map(method => [method, makeMesh(method, true)] as const);
  const tallies = Object.fromEntries(names.map(method => [method, { missingSamples: 0, missingIdentityPixels: 0 }]));
  const examples: object[] = [];
  const pixels = new Uint8Array(width * height * 4);
  let referenceSamples = 0;
  function setGroup(mesh: THREE.InstancedMesh, group: Tree[]) {
    group.forEach((tree, i) => mesh.setMatrixAt(i, tree.matrix));
    mesh.count = group.length;
    mesh.instanceMatrix.needsUpdate = true;
  }
  function draw(candidate?: THREE.InstancedMesh) {
    if (candidate) scene.add(candidate);
    // A single render orders red then black before Three.js resolves the multisample buffer.
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    if (candidate) scene.remove(candidate);
  }
  try {
    scene.add(reference);
    renderer.setRenderTarget(target);
    const gl = renderer.getContext();
    if (gl.getParameter(gl.SAMPLES) !== 4) throw Error('Replay framebuffer did not allocate four MSAA samples');
    let testedControl = false;
    for (const [batch, group] of groups.entries()) {
      setGroup(reference, group);
      draw();
      let batchSamples = 0;
      for (const { box } of group) {
        for (let y = box.min.y; y <= box.max.y; y++) for (let x = box.min.x; x <= box.max.x; x++) {
          batchSamples += Math.round(pixels[(y * width + x) * 4] * 4 / 255);
        }
      }
      referenceSamples += batchSamples;
      if (!testedControl && batchSamples > 0) {
        setGroup(control, group);
        draw(control);
        if (pixels.some((value, i) => i % 4 === 0 && value !== 0)) throw Error('Red card samples survived the identical black card control');
        testedControl = true;
      }
      for (const [method, candidate] of candidates) {
        setGroup(candidate, group);
        draw(candidate);
        for (const { instance, cutoutRow, box } of group) {
          for (let y = box.min.y; y <= box.max.y; y++) for (let x = box.min.x; x <= box.max.x; x++) {
            const red = pixels[(y * width + x) * 4];
            if (!red) continue;
            const missing = Math.round(red * 4 / 255);
            tallies[method].missingIdentityPixels++;
            tallies[method].missingSamples += missing;
            if (examples.length < 20) examples.push({ instance, cutoutRow, batch, method, x, y, red, missing });
          }
        }
      }
    }
  } finally {
    renderer.setRenderTarget(null);
    target.dispose();
    for (const mesh of [reference, control, ...candidates.map(([, mesh]) => mesh)]) {
      mesh.geometry.dispose();
      mesh.material.dispose();
      mesh.dispose();
    }
  }
  return {
    species: asset.species, width, height, batches: groups.length, referenceSamples,
    certifiedTrees: trees.length - fallback.length, fallbackTrees: fallback.length,
    gpuRowDifferences: gpuRows.filter(({ cutoutRow, gpuRow }) => cutoutRow !== gpuRow).length,
    fallbackExamples: fallback.slice(0, 20),
    tallies, examples,
  };
}

async function gpuCheck() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const rendererLabel = gl.getParameter(debug?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
  const samples = gl.getParameter(gl.SAMPLES);
  try {
    if (samples !== 4 || !/Radeon.*Direct3D11/i.test(rendererLabel)) throw Error(JSON.stringify({ samples, rendererLabel }));
    renderer.setClearColor(0, 0);
    const layout = createForestLayout();
    const results = [];
    for (const species of ['windswept', 'broadleaf', 'conifer'] satisfies SpeciesId[]) {
      const asset = await buildTreeAsset(renderer, species);
      try {
        const { packed } = packForest(layout, asset);
        results.push(replayView(renderer, asset, packed, 900, 540));
        if (species === 'windswept') results.push(replayView(renderer, asset, packed, 979, 900));
      } finally {
        for (const texture of [asset.albedoAtlas, asset.normalDepthAtlas, asset.cutoutLut]) texture.dispose();
        asset.meshGroup.traverse(object => {
          if (!(object instanceof THREE.Mesh)) return;
          object.geometry.dispose();
          for (const material of [object.material].flat()) material.dispose();
        });
      }
    }
    return { rendererLabel, samples, layoutTrees: layout.length / 4, results };
  } finally {
    renderer.dispose();
  }
}

Object.assign(window, { gpuCheck });
