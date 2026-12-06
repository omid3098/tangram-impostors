import * as THREE from 'three';
import { buildTreeAsset } from '../src/core/cutouts';
import { selectTangramRow, octUVToDir } from '../src/core/octahedral';
import { CUTOUT_FAR, CUTOUT_VIEW_EPSILON, MAX_CERTIFIED_CARD_GUARD, type SpeciesId, type TreeAsset } from '../src/core/types';
import {
  createCard2Geometry, createImpostorMaterial, createImpostorUniforms, createImpostorWireframe, createTangram6Geometry,
  createFar1Geometry, createStar16Geometry, createStrips16Geometry, defaultFramebufferMsaaRadius,
  msaaGuardRadius, perspectiveReferenceCardGuard,
  WIREFRAME_COLORS, WIREFRAME_HALO_COLORS, type ImpostorMethod,
} from '../src/engine/shaders';
import { direction, frozenPose, modes } from './cutout-holdout';
import { createVertexProbe, disposeAsset, overLimitGuard, rendererIdentity, signedTriangleArea } from './horizon-check-page';

const speciesNames = ['broadleaf', 'conifer', 'windswept'] satisfies SpeciesId[];
const v3 = { buildTreeAsset, createCard2Geometry, createImpostorMaterial, createImpostorUniforms, createImpostorWireframe, createTangram6Geometry };
const legacy = () => (window as Window & { tangramV2?: typeof v3 }).tangramV2;
type Pose = { id: string; dir: [number, number, number]; distance: number; width: number; height: number;
  elevation?: number; seam?: [number, number] };
type Options = { blend?: boolean; parallax?: boolean; guard?: number; instanced?: boolean; phase?: [number, number];
  defaultRadiusPx?: number };
type Region = { name: string; left: number; bottom: number; right: number; top: number };
const size = 640;
const clipShift = ' gl_Position.x += gl_Position.w * 1.25;';

function pose(id: string, dir: THREE.Vector3, distance: number, width = size, height = size): Pose {
  return { id, dir: dir.toArray(), distance, width, height };
}

// The original attachments are crops without camera metadata. Freeze a representative
// close view with the horizon behind the crown and measure the same rectangles in both builds.
const markedPose = { ...pose('marked-close-broadleaf', direction(35, 8), 3.65), match: 'representative',
  regions: [
    { name: 'trunk', left: 0.34, bottom: 0.09, right: 0.67, top: 0.34 },
    { name: 'lower-crown', left: 0.53, bottom: 0.34, right: 0.89, top: 0.55 },
  ] satisfies Region[],
};
const lockedPoses = [5, 12, 22, 34, 48, 62, 74, 85].flatMap((elevation, i) =>
  Array.from({ length: 8 }, (_, j): Pose => ({
    ...pose(`locked-${i * 8 + j}`, direction(j * 45 + 13.7 + 7.3 * i, elevation), [2.78, 4.25, 7.35, 13][(j + i) % 4]),
    elevation,
  })));

function useRadeon(renderer: THREE.WebGLRenderer) {
  const identity = rendererIdentity(renderer);
  if (identity.samples !== 4 || !/ANGLE.*Radeon.*Direct3D11.*vs_(?:4_1|5_0)\b/i.test(identity.rendererLabel)) {
    throw Error(`Expected Radeon ANGLE D3D11 standard 4× MSAA: ${JSON.stringify(identity)}`);
  }
  return identity;
}

function view(asset: TreeAsset, pose: Pose, instanced = false, phase?: [number, number]) {
  const instance = instanced ? new THREE.Matrix4().makeRotationY(0.23).scale(new THREE.Vector3(1.17, 1.17, 1.17)) : undefined;
  instance?.setPosition(0.25, -0.5, 0.75);
  const position = new THREE.Vector3(...pose.dir).multiplyScalar(pose.distance * asset.radius);
  if (instance) position.applyMatrix4(instance);
  const center = instance ? new THREE.Vector3().setFromMatrixPosition(instance) : new THREE.Vector3();
  const camera = new THREE.PerspectiveCamera(36, pose.width / pose.height, 0.02, 2000);
  if (phase) camera.setViewOffset(pose.width, pose.height, ...phase, pose.width, pose.height);
  camera.position.copy(position);
  camera.lookAt(center);
  camera.updateMatrixWorld();
  return { camera, instance };
}

function redSamples(pixels: Uint8Array, width: number, height: number, region?: Region) {
  const left = Math.floor((region?.left ?? 0) * width), right = Math.floor((region?.right ?? 1) * width);
  const bottom = Math.floor((region?.bottom ?? 0) * height), top = Math.floor((region?.top ?? 1) * height);
  let count = 0;
  for (let y = bottom; y < top; y++) for (let x = left; x < right; x++) {
    count += Math.round(pixels[(y * width + x) * 4] * 4 / 255);
  }
  return count;
}

function referenceHash(pixels: Uint8Array) {
  // Retain every resolved reference pixel in the digest, including all alpha-to-coverage levels.
  return crypto.subtle.digest('SHA-256', new Uint8Array(pixels)).then(hash =>
    Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, '0')).join(''));
}

function measureView(renderer: THREE.WebGLRenderer, asset: TreeAsset, pose: Pose, options: Options = {}, regions?: Region[],
  control = false, injectClip = false) {
  const base = legacy();
  const api = base ?? v3;
  const { width, height } = pose;
  const { camera, instance } = view(asset, pose, options.instanced, options.phase);
  const scene = new THREE.Scene();
  const gl = renderer.getContext();
  const target = options.defaultRadiusPx === undefined
    ? new THREE.WebGLRenderTarget(width, height, { samples: 4, depthBuffer: false }) : null;
  let uvGuard = options.guard;
  if (!target) {
    renderer.setSize(width, height, false);
    const projection = camera.projectionMatrix.elements;
    const sampleGuard = options.defaultRadiusPx! / Math.min(width * projection[0], height * projection[5]);
    const center = instance ? new THREE.Vector3().setFromMatrixPosition(instance) : new THREE.Vector3();
    const depth = -center.clone().applyMatrix4(camera.matrixWorldInverse).z;
    const eye = camera.position.clone().sub(center);
    uvGuard ??= perspectiveReferenceCardGuard(sampleGuard, asset.cardHalfExtent * (instance ? 1.17 : 1),
      depth, eye.x, eye.y, eye.z, camera.matrixWorldInverse.elements,
      instance ? Math.cos(0.23) : 1, instance ? -Math.sin(0.23) : 0);
  }
  const pixels = new Uint8Array(width * height * 4);
  const uniforms = api.createImpostorUniforms(asset, camera.position, true);
  // Use one Card2 shader to count the same surviving samples for both geometry builds.
  const referenceUniforms = base && regions
    ? v3.createImpostorUniforms({ ...asset, tangramRows: [] }, camera.position, true) : uniforms;
  uniforms.uBlend.value = options.blend ?? true;
  uniforms.uParallax.value = options.parallax ?? true;
  const meshes: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] = [];

  function mesh(method: ImpostorMethod, style: 'black' | 'red' | 'union', clip = false) {
    const materialApi = method === 'card' && regions ? v3 : api;
    const source = method === 'card' ? materialApi.createCard2Geometry
      : method === 'tangram' ? api.createTangram6Geometry
        : { far1: createFar1Geometry, star: createStar16Geometry, strips: createStrips16Geometry }[method];
    const geometry = source(asset.cardHalfExtent);
    if (instance && uvGuard !== undefined) {
      geometry.setAttribute('aCardGuard', new THREE.InstancedBufferAttribute(new Float32Array([uvGuard]), 1));
    }
    const guard = uvGuard === undefined ? undefined : { value: uvGuard };
    const material = materialApi.createImpostorMaterial(method, method === 'card' ? referenceUniforms : uniforms, undefined, guard);
    material.depthTest = material.depthWrite = false;
    material.blending = THREE.NoBlending;
    material.fragmentShader = style === 'union'
      ? 'out vec4 outColor; void main() { outColor = vec4(1.0, 0.0, 0.0, 1.0); }'
      : material.fragmentShader.replace(/}\s*$/, `outColor.rgb = vec3(${style === 'red' ? '1.0' : '0.0'}, 0.0, 0.0);\n}`);
    if (clip) {
      const project = 'gl_Position = projectionMatrix * viewPosition;';
      if (!material.vertexShader.includes(project)) throw Error('Cannot inject clipping control');
      material.vertexShader = material.vertexShader.replace(project, project + clipShift);
    }
    const object = instance ? new THREE.InstancedMesh(geometry, material, 1) : new THREE.Mesh(geometry, material);
    if (object instanceof THREE.InstancedMesh) object.setMatrixAt(0, instance!);
    object.frustumCulled = false;
    object.renderOrder = style === 'black' ? 1 : 0;
    meshes.push(object);
    return object;
  }

  function draw(...objects: typeof meshes) {
    scene.clear();
    scene.add(...objects);
    renderer.setRenderTarget(target);
    if (gl.getParameter(gl.SAMPLES) !== 4) throw Error('Framebuffer did not allocate four real samples');
    renderer.render(scene, camera);
    if (target) renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    else gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    return redSamples(pixels, width, height);
  }

  try {
    const red = mesh('card', 'red');
    const samples = draw(red);
    const hash = regions ? referenceHash(pixels) : undefined;
    const candidate = mesh('tangram', 'black', injectClip);
    const missingSamples = draw(red, candidate);
    if (injectClip) candidate.material.vertexShader = candidate.material.vertexShader.replace(clipShift, '');
    const probe = createVertexProbe(renderer, candidate.geometry, candidate.material, instance, Boolean(base));
    let vertices;
    try {
      vertices = probe.read(camera);
    } finally {
      probe.dispose();
    }
    const activeTriangles = vertices[0][3];
    let summedPrimitiveAreaUv = 0, nonDegenerateTriangles = 0;
    for (let i = 0; i < vertices.length; i += 3) {
      const [[a, b], [c, d], [e, f]] = vertices.slice(i, i + 3);
      const area = Math.abs(signedTriangleArea([[a, b], [c, d], [e, f]]));
      if (area > 1e-10) nonDegenerateTriangles++;
      summedPrimitiveAreaUv += area;
    }
    if (!base && (vertices.some(([, , row, active]) => row !== vertices[0][2] || active !== activeTriangles)
      || activeTriangles !== nonDegenerateTriangles)) throw Error('Active count disagrees with submitted geometry');
    const fallbackActive = base ? vertices.some(value => value[3] !== 1) : activeTriangles === 2;
    const measurements = {
      id: pose.id, elevation: pose.elevation, samples, missingSamples, fallbackActive,
      row: base ? null : vertices[0][2], activeTriangles: nonDegenerateTriangles, summedPrimitiveAreaUv,
    };
    if (regions) {
      const coverage = mesh('tangram', 'union');
      const blackCard = mesh('card', 'black');
      const unionSamples = draw(coverage);
      const emptySamples = draw(coverage, blackCard);
      return { ...measurements, unionSamples, emptySamples, hash,
        regions: regions.map(region => ({ name: region.name, emptySamples: redSamples(pixels, width, height, region) })) };
    }
    if (control) {
      const identicalCardSamples = draw(red, mesh('card', 'black'));
      const clippedSamples = draw(red, mesh('card', 'black', true));
      if (identicalCardSamples || !clippedSamples) throw Error('MSAA sample-identity controls did not discriminate clipping');
      const legacyMissing = Object.fromEntries((['far1', 'star', 'strips'] as const).map(method => [method, draw(red, mesh(method, 'black'))]));
      const starFootprintSamples = draw(mesh('star', 'union'));
      const cardFootprintSamples = draw(mesh('card', 'union'));
      return { ...measurements, identicalCardSamples, clippedSamples, legacyMissing, starFootprintSamples, cardFootprintSamples };
    }
    return measurements;
  } finally {
    renderer.setRenderTarget(null);
    target?.dispose();
    for (const object of meshes) {
      object.geometry.dispose();
      object.material.dispose();
      if (object instanceof THREE.InstancedMesh) object.dispose();
    }
  }
}

function certifiedPoses(species: SpeciesId) {
  const poses = [-11.75, -1e-4, 0, 8, 45, 85, 90].flatMap(elevation => [13.7, 95, 217, 313].flatMap(azimuth =>
    [2.3501, 5.9999, 6, 8].map(distance => pose(`certified-${elevation}-${azimuth}-${distance}`,
      elevation === 90 ? new THREE.Vector3(0, 1, 0) : direction(azimuth, elevation), distance, 384, 384))));
  for (const [u, v] of [[17 / 28, 12 / 28], [0.50001, 0.49999], [0, 0.50001], [1, 0.75]]) {
    poses.push({ ...pose(`texel-seam-${u}-${v}`, octUVToDir(u, v), 4, 384, 384), seam: [u, v] });
  }
  if (species === 'broadleaf') {
    const dir = new THREE.Vector3(...frozenPose.dir);
    poses.push(pose('frozen-near', dir, 1 / frozenPose.invDist), pose('frozen-row-2394', dir, 4.25));
  }
  return poses;
}

function fallbackCases() {
  const normal = pose('normal', direction(35, 18), 4, 384, 384);
  return [
    { pose: { ...normal, id: '979x135', width: 979, height: 135, distance: 370 }, options: {}, expected: false },
    { pose: { ...normal, id: '979x110', width: 979, height: 110, distance: 370 }, options: {}, expected: true },
    { pose: { ...normal, id: 'guard-exact' }, options: { guard: MAX_CERTIFIED_CARD_GUARD }, expected: false },
    { pose: { ...normal, id: 'guard-over' }, options: { guard: overLimitGuard }, expected: true },
    ...modes.filter(mode => !mode.blend || !mode.parallax).map(mode => ({
      pose: { ...normal, id: `blend-${mode.blend}-parallax-${mode.parallax}` }, options: mode, expected: true,
    })),
  ];
}

async function gpuCheck(injectClip = false, defaultFramebuffer = false) {
  if (legacy()) throw Error('Certified and fallback audits require v3');
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', alpha: true });
  const identity = useRadeon(renderer);
  const radiusPx = defaultFramebuffer ? defaultFramebufferMsaaRadius(renderer, identity.samples) : msaaGuardRadius(4, true);
  const defaultRadiusPx = defaultFramebuffer ? radiusPx : undefined;
  renderer.setClearColor(0, 0);
  const certified = [], fallback = [], controls = [];
  try {
    for (const species of speciesNames) {
      if (injectClip && species !== 'broadleaf') continue;
      const asset = await buildTreeAsset(renderer, species);
      try {
        if (!asset.tangramAssetValid) throw Error(`${species} live Tangram certificate was rejected`);
        for (const item of certifiedPoses(species)) {
          if (injectClip && item.id !== 'frozen-near') continue;
          for (const instanced of injectClip ? [false] : [false, true]) {
            const result = measureView(renderer, asset, item, { instanced, defaultRadiusPx }, undefined, false, injectClip);
            const rowFor = (dir: Pose['dir']) => selectTangramRow(dir, item.distance, asset.nearSplitR).rowIndex;
            const expected = rowFor(item.dir);
            const [u, v] = item.seam ?? [0, 0];
            // The instance transform and Float32 projection can round an exact seam to either side.
            const offsets = [-1e-7, 0, 1e-7];
            const boundaryRows = item.seam ? [...new Set(offsets.flatMap(du => offsets.map(dv => rowFor(octUVToDir(
              THREE.MathUtils.clamp(u + du, 0, 1), THREE.MathUtils.clamp(v + dv, 0, 1)).toArray()))))] : [];
            if (item.distance === CUTOUT_FAR) {
              boundaryRows.push(selectTangramRow(item.dir, CUTOUT_FAR - 2 * CUTOUT_VIEW_EPSILON, asset.nearSplitR).rowIndex);
            }
            if (result.fallbackActive || !result.samples || (result.row !== expected && !boundaryRows.includes(result.row!))) {
              throw Error(`Certified sweep selected invalid geometry: ${JSON.stringify({ species, expected, boundaryRows, instanced, ...result })}`);
            }
            certified.push({ species, instanced, expected, ...(boundaryRows.length ? { boundaryRows } : {}), ...result });
          }
        }
        if (injectClip) continue;
        for (const { pose, options, expected } of fallbackCases()) for (const instanced of [false, true]) {
          // At the two short viewports the tree is about one pixel high. Replay
          // an eighth-pixel grid so narrow silhouettes cannot fall between probes.
          const offsets = Array.from({ length: 8 }, (_, i) => (i - 4) / 8);
          const phases: [number, number][] = pose.width === 979
            ? offsets.flatMap(x => offsets.map((y): [number, number] => [x, y])) : [[0, 0]];
          const replays = phases.map(phase => measureView(renderer, asset, pose, { ...options, instanced, phase, defaultRadiusPx }));
          const samples = replays.reduce((sum, replay) => sum + replay.samples, 0);
          const missingSamples = replays.reduce((sum, replay) => sum + replay.missingSamples, 0);
          if (!samples || replays.some(replay => replay.fallbackActive !== expected)) {
            throw Error(`Fallback replay did not exercise the expected geometry: ${JSON.stringify({ species, expected, instanced, replays })}`);
          }
          fallback.push({ species, expected, instanced, ...replays[0], samples, missingSamples, phases });
        }
        controls.push({ species, ...measureView(renderer, asset, pose('controls', direction(35, 18), 4),
          { defaultRadiusPx }, undefined, true) });
      } finally {
        disposeAsset(asset);
      }
    }
    return { ...identity, defaultFramebuffer, radiusPx, certified, fallback, controls };
  } finally {
    renderer.dispose();
  }
}

async function swiftShaderCheck(injectClip = false) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  try {
    const identity = rendererIdentity(renderer);
    if (identity.samples !== 4 || !/ANGLE.*SwiftShader/i.test(identity.rendererLabel)) {
      throw Error(`Expected SwiftShader 4× MSAA: ${JSON.stringify(identity)}`);
    }
    renderer.setClearColor(0, 0);
    const results = [];
    let clippedSamples = 0;
    for (const species of injectClip ? ['broadleaf'] as const : speciesNames) {
      const asset = await buildTreeAsset(renderer, species);
      try {
        const { tangramAssetValid } = asset;
        if (!tangramAssetValid) throw Error(`${species} live Tangram certificate was rejected`);
        for (const elevation of injectClip ? [18] : [5, 18, 75]) {
          const item = pose('swiftshader-' + elevation, direction(35, elevation), 7.35, 384, 384);
          const check = measureView(renderer, asset, item, {}, undefined, !injectClip, injectClip);
          const { samples, activeTriangles, missingSamples } = check;
          const row = { species, elevation, samples, tangramAssetValid };
          results.push({ ...row, method: 'tangram', activeTriangles, missingSamples });
          if ('legacyMissing' in check && check.legacyMissing) {
            clippedSamples += check.clippedSamples;
            results.push({ ...row, method: 'star', missingSamples: check.legacyMissing.star,
              starFootprintSamples: check.starFootprintSamples, cardFootprintSamples: check.cardFootprintSamples });
          }
        }
      } finally {
        disposeAsset(asset);
      }
    }
    return { ...identity, results, clippedSamples };
  } finally {
    renderer.dispose();
  }
}

async function lockedViewCheck() {
  const base = legacy(), api = base ?? v3;
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', alpha: true });
  const identity = useRadeon(renderer);
  renderer.setClearColor(0, 0);
  const results = [];
  try {
    for (const species of speciesNames) {
      const asset = await api.buildTreeAsset(renderer, species);
      let reference: TreeAsset | undefined;
      try {
        // Compare geometry against one reference: the frozen v2 build baked its atlas on the GPU.
        // Keep v2's geometry, rows and shader, and give both versions the current live textures.
        if (base) reference = await v3.buildTreeAsset(renderer, species);
        const measuredAsset = reference ? { ...asset, albedoAtlas: reference.albedoAtlas,
          normalDepthAtlas: reference.normalDepthAtlas } : asset;
        const measures = async (item: Pose, regions: Region[]) => {
          const measured = measureView(renderer, measuredAsset, item, {}, regions);
          if (!('hash' in measured) || !measured.hash) throw Error('Missing reference identity digest');
          return { ...measured, hash: await measured.hash };
        };
        const views = [];
        for (const item of lockedPoses) views.push(await measures(item, []));
        const marked = species === 'broadleaf' ? await measures(markedPose, markedPose.regions) : null;
        results.push({ species, views, marked });
      } finally {
        if (reference) disposeAsset(reference);
        disposeAsset(asset);
      }
    }
    return { ...identity, revision: base ? 'v2-cfab589' : 'v3', markedPose, results };
  } finally {
    renderer.dispose();
  }
}

async function captureWireframe(name: SpeciesId, elevation: number | 'marked', theme: 'dark' | 'light', blend: boolean) {
  const api = legacy() ?? v3;
  const item = elevation === 'marked' ? markedPose : pose(`wireframe-${elevation}`, direction(35, elevation), 3.65);
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: true });
  try {
    useRadeon(renderer);
    renderer.setSize(item.width, item.height, false);
    renderer.setClearColor(theme === 'dark' ? 0x141925 : 0xf2f5f8);
    const asset = await api.buildTreeAsset(renderer, name);
    try {
      const { camera } = view(asset, item);
      const uniforms = api.createImpostorUniforms(asset, camera.position, true);
      uniforms.uBlend.value = blend;
      const geometry = api.createTangram6Geometry(asset.cardHalfExtent);
      const projection = camera.projectionMatrix.elements;
      const distance = camera.position.length();
      const sampleGuard = msaaGuardRadius(4, true) / Math.min(item.width * projection[0], item.height * projection[5]);
      // The camera is perpendicular to the reference card in these captures.
      const guard = api === v3
        ? perspectiveReferenceCardGuard(sampleGuard, asset.cardHalfExtent, distance,
          ...camera.position.toArray(), camera.matrixWorldInverse.elements)
        : Math.fround(Math.fround(sampleGuard) * distance / asset.cardHalfExtent * (1 + (asset.cardHalfExtent / distance) ** 2));
      const cardGuard = { value: guard };
      const material = api.createImpostorMaterial('tangram', uniforms, 4, cardGuard);
      const main = new THREE.Mesh(geometry, material);
      const wire = api.createImpostorWireframe('tangram', geometry, uniforms, cardGuard);
      wire.material.uniforms.uWireColor.value.setHex(WIREFRAME_COLORS[theme].tangram);
      wire.material.uniforms.uWireHaloColor?.value.setHex(WIREFRAME_HALO_COLORS[theme]);
      const scene = new THREE.Scene();
      scene.add(main, wire);
      try {
        renderer.render(scene, camera);
        const png = renderer.domElement.toDataURL('image/png').split(',')[1];
        const probe = createVertexProbe(renderer, geometry, material, undefined, api !== v3);
        try {
          const vertices = probe.read(camera);
          return { png, pose: item, guard, activeTriangles: api === v3 ? vertices[0][3] : null };
        } finally {
          probe.dispose();
        }
      } finally {
        geometry.dispose();
        material.dispose();
        wire.geometry.dispose();
        wire.material.dispose();
      }
    } finally {
      disposeAsset(asset);
    }
  } finally {
    renderer.dispose();
    renderer.forceContextLoss();
  }
}

Object.assign(window, { gpuCheck, lockedViewCheck, captureWireframe, swiftShaderCheck });
