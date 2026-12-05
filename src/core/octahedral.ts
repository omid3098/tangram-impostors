import * as THREE from 'three';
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

export function octUVToDir(u: number, v: number, out = new THREE.Vector3()): THREE.Vector3 {
  const x = u - v,
    z = u + v - 1;
  return out.set(x, Math.max(0, 1 - Math.abs(x) - Math.abs(z)), z).normalize();
}

export function hemiOctaBasis(dir: THREE.Vector3) {
  const forward = new THREE.Vector3(dir.x, Math.max(0, dir.y), dir.z).normalize();
  if (!forward.lengthSq()) forward.set(0, 0, 1);
  const { x, y, z } = forward;
  const inv = 1 / (1 + y);
  const b = -x * z * inv;
  const right = new THREE.Vector3(1 - x * x * inv, -x, b);
  const up = new THREE.Vector3(-b, z, z * z * inv - 1);
  return { forward, right, up };
}
export { hemiOctaBasis as computeViewBasis };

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

export function bleedAtlasEdges(albedo: Uint8Array, normalDepth: Uint8Array) {
  const colors = new Uint32Array(albedo.buffer, albedo.byteOffset, albedo.length / 4);
  const normals = new Uint32Array(normalDepth.buffer, normalDepth.byteOffset, normalDepth.length / 4);
  const queue = new Int32Array(TILE_SIZE ** 2);
  const offsets = [-ATLAS_SIZE - 1, -ATLAS_SIZE, -ATLAS_SIZE + 1, -1, 1, ATLAS_SIZE - 1, ATLAS_SIZE, ATLAS_SIZE + 1];
  for (let ty = 0; ty < ATLAS_SIZE; ty += TILE_SIZE)
    for (let tx = 0; tx < ATLAS_SIZE; tx += TILE_SIZE) {
      let end = 0;
      for (let y = ty + TILE_GUTTER; y < ty + TILE_SIZE - TILE_GUTTER; y++) {
        const row = y * ATLAS_SIZE + tx;
        for (let x = TILE_GUTTER; x < TILE_SIZE - TILE_GUTTER; x++) {
          const pixel = row + x, a = pixel * 4 + 3;
          if (albedo[a] && !(albedo[a - 4] && albedo[a + 4] && albedo[a - 4 * ATLAS_SIZE] && albedo[a + 4 * ATLAS_SIZE]))
            queue[end++] = pixel;
        }
      }
      const opaque = end;
      let start = 0;
      // Interior texels cannot grow the silhouette. The scissor leaves room for all four rings.
      for (let ring = 0; ring < TILE_GUTTER; ring++) {
        const nextRing = end;
        while (start < nextRing) {
          const src = queue[start++];
          for (const offset of offsets) {
            const dst = src + offset, alpha = dst * 4 + 3;
            if (albedo[alpha]) continue;
            colors[dst] = colors[src];
            normals[dst] = normals[src];
            albedo[alpha] = 1;
            queue[end++] = dst;
          }
        }
      }
      for (let i = opaque; i < end; i++) albedo[queue[i] * 4 + 3] = 0;
    }
}

export function bakeOctahedralAtlases(renderer: THREE.WebGLRenderer, species: SpeciesId) {
  const start = performance.now();
  const { group, triangleCount, radius, groundY } = createProceduralTree(species);
  const scene = new THREE.Scene();
  scene.add(group);
  const cardHalfExtent = radius * (TILE_SIZE / (TILE_SIZE - 2 * TILE_GUTTER)) * 1.03;
  const camera = new THREE.OrthographicCamera(-cardHalfExtent, cardHalfExtent, cardHalfExtent, -cardHalfExtent, 0.1, 6);
  const target = new THREE.WebGLRenderTarget(ATLAS_SIZE, ATLAS_SIZE, {
    count: 2,
    type: THREE.UnsignedByteType,
    format: THREE.RGBAFormat,
    depthBuffer: true,
    stencilBuffer: false,
    generateMipmaps: false,
  });
  const material = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    vertexColors: true,
    blending: THREE.NoBlending,
    glslVersion: THREE.GLSL3,
    uniforms: { forward: { value: new THREE.Vector3() }, halfExtent: { value: cardHalfExtent } },
    vertexShader: `
      varying vec3 vColorBake, vNormalBake, vWorld;
      void main() {
        vWorld = (modelMatrix * vec4(position,1.)).xyz;
        vNormalBake = mat3(modelMatrix) * normal;
        vColorBake = color;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: `
      uniform vec3 forward;
      uniform float halfExtent;
      varying vec3 vColorBake, vNormalBake, vWorld;
      layout(location = 0) out vec4 albedo;
      layout(location = 1) out vec4 normalDepth;
      void main() {
        vec3 n = normalize(vNormalBake) * (gl_FrontFacing ? 1. : -1.);
        albedo = vec4(vColorBake, 1.);
        normalDepth = vec4(n * .5 + .5, .5 + .5 * dot(vWorld, forward) / halfExtent);
      }`,
  });
  scene.overrideMaterial = material;
  const previous = renderer.getRenderTarget(),
    face = renderer.getActiveCubeFace(),
    mip = renderer.getActiveMipmapLevel();
  const gl = renderer.getContext() as WebGL2RenderingContext;
  const previousViewport = renderer.getCurrentViewport(new THREE.Vector4());
  const previousScissor = previous
    ? new THREE.Vector4().fromArray(gl.getParameter(gl.SCISSOR_BOX))
    : undefined;
  const previousScissorTest = previous ? gl.isEnabled(gl.SCISSOR_TEST) : false;
  const autoClear = renderer.autoClear,
    xr = renderer.xr.enabled;
  const albedoBytes = new Uint8Array(ATLAS_SIZE * ATLAS_SIZE * 4),
    normalDepthBytes = new Uint8Array(albedoBytes.length);
  try {
    renderer.xr.enabled = false;
    renderer.autoClear = false;
    renderer.setRenderTarget(target);
    renderer.state.buffers.color.setMask(true);
    renderer.state.buffers.depth.setMask(true);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.COLOR, 1, [0.5, 0.5, 1, 0.5]);
    renderer.clear(false, true, false);
    for (let gy = 0; gy < ATLAS_GRID; gy++)
      for (let gx = 0; gx < ATLAS_GRID; gx++) {
        const { forward, up } = hemiOctaBasis(octUVToDir(gx / ATLAS_CELLS, gy / ATLAS_CELLS));
        camera.position.copy(forward).multiplyScalar(3);
        camera.up.copy(up);
        camera.lookAt(0, 0, 0);
        material.uniforms.forward.value.copy(forward);
        // Target viewport is in physical texels even when the display has a high pixel ratio.
        target.viewport.set(gx * TILE_SIZE, gy * TILE_SIZE, TILE_SIZE, TILE_SIZE);
        target.scissorTest = true;
        target.scissor.set(
          gx * TILE_SIZE + TILE_GUTTER,
          gy * TILE_SIZE + TILE_GUTTER,
          TILE_SIZE - 2 * TILE_GUTTER,
          TILE_SIZE - 2 * TILE_GUTTER
        );
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
      }
    renderer.readRenderTargetPixels(target, 0, 0, ATLAS_SIZE, ATLAS_SIZE, albedoBytes);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    renderer.readRenderTargetPixels(target, 0, 0, ATLAS_SIZE, ATLAS_SIZE, normalDepthBytes);
  } finally {
    if (previous && previousScissor) {
      // An active viewport/scissor can override its target's defaults. Restore both states independently.
      const viewport = previous.viewport.clone(),
        scissor = previous.scissor.clone(),
        test = previous.scissorTest;
      previous.viewport.copy(previousViewport);
      previous.scissor.copy(previousScissor);
      previous.scissorTest = previousScissorTest;
      renderer.setRenderTarget(previous, face, mip);
      previous.viewport.copy(viewport);
      previous.scissor.copy(scissor);
      previous.scissorTest = test;
    } else renderer.setRenderTarget(null);
    renderer.autoClear = autoClear;
    renderer.xr.enabled = xr;
    target.dispose();
    material.dispose();
    scene.remove(group);
  }
  bleedAtlasEdges(albedoBytes, normalDepthBytes);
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
