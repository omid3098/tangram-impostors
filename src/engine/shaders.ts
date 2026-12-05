import * as THREE from 'three';
import {
  A2C_ALPHA_MIN, ALPHA_CUTOFF, ATLAS_CELLS, ATLAS_GRID, CUTOUT_CELLS, CUTOUT_FAR, CUTOUT_HORIZON_TIER_ROWS, CUTOUT_MIN_SIN,
  CUTOUT_NEAR, CUTOUT_SEAM_PAD, CUTOUT_SUBDIV, CUTOUT_TRI_COUNT, CUTOUT_VIEW_EPSILON,
  LEGACY_CUTOUT_CELLS, MAX_CERTIFIED_CARD_GUARD, MAX_PARALLAX_SHIFT, STAR_RADIUS_UV, STAR_RAYS, STRIPS_ROWS,
  TANGRAM_BAND_MAX, TANGRAM_BAND_MIN, TANGRAM_FAR_MAX, TANGRAM_FAR_MIN,
  TANGRAM_COORD_MIN, TANGRAM_COORD_STEP, TANGRAM_HORIZON_ROWS_PER_TIER, TANGRAM_TOTAL_ROWS,
  TANGRAM_TEX_ROWS_PER_SCANLINE, TANGRAM_UPPER_ROWS, TANGRAM_UPPER_ROWS_PER_TIER,
  TILE_GUTTER, TILE_SIZE, type SingleMethodId, type ThemeId, type TreeAsset,
} from '../core/types';
import { LEGACY_FAR_OFFSET, LEGACY_STAR_OFFSET, LEGACY_STRIPS_OFFSET, tangramGuardMasks } from '../core/cutout-layout';

export type ImpostorMethod = Exclude<SingleMethodId, 'mesh'>;

const maxCardOffset = (min: number, max: number) => 2 * Math.max(0.5 - min, max - 0.5);
const bandOffset = maxCardOffset(TANGRAM_BAND_MIN, TANGRAM_BAND_MAX);
const farOffset = maxCardOffset(TANGRAM_FAR_MIN, TANGRAM_FAR_MAX);
// Rotation preserves the band diagonal; a star rim can extend beyond the card from its center.
const cutoutRadii: Record<ImpostorMethod, number> = {
  tangram: Math.hypot(bandOffset, bandOffset),
  far1: Math.hypot(farOffset, farOffset),
  star: Math.SQRT2 + 2 * STAR_RADIUS_UV,
  strips: Math.hypot(bandOffset, bandOffset),
  card: Math.SQRT2,
};

export function setImpostorBounds(geometry: THREE.BufferGeometry, cardHalfExtent: number, method: ImpostorMethod) {
  const radius = cardHalfExtent * cutoutRadii[method] * 1.01;
  const max = new THREE.Vector3(radius, radius, radius);
  geometry.boundingBox = new THREE.Box3(max.clone().negate(), max);
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), radius);
}

function geometry(method: ImpostorMethod, attribute: string, coordinates: number[], stride: number, indices: number[], cardHalfExtent: number): THREE.BufferGeometry {
  const result = new THREE.BufferGeometry();
  result.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(coordinates.length / stride * 3), 3));
  result.setAttribute(attribute, new THREE.Float32BufferAttribute(coordinates, stride));
  result.setIndex(indices);
  setImpostorBounds(result, cardHalfExtent, method);
  return result;
}

export function createStrips16Geometry(cardHalfExtent: number): THREE.BufferGeometry {
  const corners: number[] = [];
  const indices: number[] = [];
  for (let patch = 0; patch < STRIPS_ROWS; patch++) {
    const base = patch * 4;
    for (let corner = 0; corner < 4; corner++) corners.push(patch, corner);
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return geometry('strips', 'aPatchCorner', corners, 2, indices, cardHalfExtent);
}

export function createTangram6Geometry(cardHalfExtent: number): THREE.BufferGeometry {
  const corners: number[] = [];
  const barycentric = new Float32Array(18 * 3);
  for (let triangle = 0; triangle < 6; triangle++) {
    for (let corner = 0; corner < 3; corner++) {
      corners.push(triangle, corner);
      barycentric[(3 * triangle + corner) * 3 + corner] = 1;
    }
  }
  const result = new THREE.BufferGeometry();
  result.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(18 * 3), 3));
  result.setAttribute('aTriCorner', new THREE.Float32BufferAttribute(corners, 2));
  result.setAttribute('aBarycentric', new THREE.BufferAttribute(barycentric, 3));
  setImpostorBounds(result, cardHalfExtent, 'tangram');
  return result;
}
export const createFar1Geometry = (cardHalfExtent: number) => geometry('far1', 'aCorner', [0, 1, 2, 3], 1, [0, 1, 2, 0, 2, 3], cardHalfExtent);
export const createCard2Geometry = (cardHalfExtent: number) =>
  geometry('card', 'aCardUV', [0, 0, 1, 0, 1, 1, 0, 1], 2, [0, 1, 2, 0, 2, 3], cardHalfExtent);

export function createStar16Geometry(cardHalfExtent: number): THREE.BufferGeometry {
  const rays = [-1];
  const indices: number[] = [];
  for (let ray = 0; ray < STAR_RAYS; ray++) {
    rays.push(ray);
    indices.push(0, ray + 1, (ray + 1) % STAR_RAYS + 1);
  }
  return geometry('star', 'aRay', rays, 1, indices, cardHalfExtent);
}

const methodDefines: Record<ImpostorMethod, string> = {
  tangram: 'TANGRAM', far1: 'FAR', star: 'STAR', strips: 'STRIPS', card: 'CARD',
};

export const WIREFRAME_COLORS: Record<ThemeId, Record<ImpostorMethod, number>> = {
  dark: { tangram: 0x2dd4bf, far1: 0xa78bfa, star: 0xf59e0b, strips: 0x60a5fa, card: 0x94a3b8 },
  light: { tangram: 0x0f766e, far1: 0x6d28d9, star: 0xb45309, strips: 0x1d4ed8, card: 0x475569 },
};
export const WIREFRAME_HALO_COLORS: Record<ThemeId, number> = { dark: 0x0b101b, light: 0xf8fafc };

// ANGLE's offscreen D3D11 render targets request the standard pattern at feature level 10.1+.
// The default swap chain uses quality 0, so its pattern requires independent confirmation.
export function msaaGuardRadius(samples: number, standardPattern = false) {
  return samples <= 1 ? 0 : samples === 4 && standardPattern ? 0.405 : 0.71;
}

const guardRounding = 2 ** -20;
const nearDistance = CUTOUT_NEAR - CUTOUT_VIEW_EPSILON;
// Keep the inclusive CPU limit when the threshold falls between Float32 values.
const gpuNearDistance = Math.fround(nearDistance);

/** Perspective reference plane for scene materials, whose viewport and guard are shared with the CPU. */
export function perspectiveReferenceCardGuard(sampleGuard: number, extent: number, depth: number,
  dx: number, dy: number, dz: number, view: readonly number[], basisX = 1, basisZ = 0) {
  const horizontal = Math.sqrt(dx * dx + dz * dz);
  const y = Math.max(0, dy);
  const distance = Math.sqrt(horizontal * horizontal + y * y);
  if (!(distance > 0 && extent > 0)) return Infinity;
  const nx = dx / distance, ny = y / distance, nz = dz / distance;
  const upright = horizontal >= 1e-4 * distance;
  const rightLength = upright ? horizontal : Math.hypot(basisX, basisZ);
  const rx = (upright ? dz : basisX) / rightLength;
  const rz = (upright ? -dx : basisZ) / rightLength;
  const ux = ny * rz, uy = nz * rx - nx * rz, uz = -ny * rx;
  const wSpan = extent * (Math.abs(view[2] * rx + view[10] * rz)
    + Math.abs(view[2] * ux + view[6] * uy + view[10] * uz));
  const farW = depth + wSpan;
  if (!(depth - wSpan > guardRounding * farW)) return Infinity;
  if (sampleGuard === 0) return 0;
  // The inverse homography's denominator changes by at most 2 * W * |d(1/W)|.
  // Bound its numerator by the orthonormal basis plus the rank-one perspective term.
  const nScreenX = view[0] * nx + view[4] * ny + view[8] * nz;
  const nScreenY = view[1] * nx + view[5] * ny + view[9] * nz;
  const slope = Math.sqrt(nScreenX * nScreenX + nScreenY * nScreenY) / distance;
  const denominator = 1 - 2 * farW * sampleGuard * slope;
  if (!(denominator > guardRounding)) return Infinity;
  const eyeRight = dx * rx + dz * rz;
  const eyeUp = dx * ux + dy * uy + dz * uz;
  const eyeOffset = Math.sqrt(eyeRight * eyeRight + eyeUp * eyeUp);
  const jacobian = (1 + (eyeOffset + Math.SQRT2 * extent) * slope) / extent;
  return Math.fround(farW * sampleGuard * jacobian / denominator * (1 + guardRounding) + guardRounding);
}

const basisGLSL = /* glsl */ `
void viewBasis(vec3 viewDir, out vec3 right, out vec3 up) {
  float x = viewDir.x;
  float y = viewDir.y;
  float z = viewDir.z;
  float inv = 1.0 / (1.0 + y);
  float b = -x * z * inv;
  right = vec3(1.0 - x * x * inv, -x, b);
  up = vec3(-b, z, z * z * inv - 1.0);
}

void cardBasis(vec3 n, out vec3 right, out vec3 up) {
  vec3 r = vec3(n.z, 0.0, -n.x);
  right = dot(r, r) < 1e-8 ? vec3(1.0, 0.0, 0.0) : normalize(r);
  up = cross(n, right);
}
`;

const vertexShader = /* glsl */ `
uniform highp usampler2D uCutoutLut;
#ifdef TANGRAM
  uniform highp usampler2D uTangramLut;
  uniform bool uTangramValid;
  uniform int uTangramRowCount;
  uniform float uNearSplitInvDist;
  uniform bool uBlend;
  uniform bool uParallax;
  uniform bool uIsShadow;
  #ifdef SCENE_TANGRAM_ROW
    #ifdef USE_INSTANCING
      in float aTangramRow;
    #else
      uniform float uTangramRow;
    #endif
  #endif
#endif
uniform float uCardHalfExtent;
uniform float uTreeRadius;
uniform vec3 uViewPosition;
uniform vec3 uShadowLightDir;
#if !defined(CARD) && !defined(DEPTH_PASS)
  #if defined(SCENE_CARD_GUARD) && defined(USE_INSTANCING)
    in float aCardGuard;
  #elif defined(SCENE_CARD_GUARD)
    uniform float uCardGuard;
  #else
    uniform vec4 uViewport;
    uniform float uMsaaRadiusPx;
  #endif
#endif
const float PI = 3.141592653589793;
const float BAND_MIN = ${TANGRAM_BAND_MIN};
const float BAND_RANGE = ${TANGRAM_BAND_MAX - TANGRAM_BAND_MIN};
const float FAR_MIN = ${TANGRAM_FAR_MIN};
const float FAR_RANGE = ${TANGRAM_FAR_MAX - TANGRAM_FAR_MIN};

#if defined(TANGRAM)
  in vec2 aTriCorner;
#elif defined(STRIPS)
  in vec2 aPatchCorner;
#elif defined(FAR)
  in float aCorner;
#elif defined(STAR)
  in float aRay;
#else
  in vec2 aCardUV;
#endif

#ifdef WIREFRAME
  in vec3 aBarycentric;
  out vec3 vBarycentric;
#else
  flat out vec3 vWeights;
  flat out vec2 vFrameA;
  flat out vec2 vFrameB;
  flat out vec2 vFrameC;
  flat out mat3 vCardFromClip;
  flat out vec3 vCardRight;
  flat out vec3 vCardUp;
  flat out vec3 vEye;
  #ifdef DEPTH_PASS
    flat out vec3 vCardDepth;
  #else
    out float vFogDepth;
    flat out float vInstanceValue;
    flat out mat3 vLocalToWorld;
  #endif
#endif

${basisGLSL}
`;

const projectFrameGLSL = /* glsl */ `
vec4 projectFrame(vec2 frame, vec3 point, vec3 ray, out float l) {
  vec2 oct = frame / float(${ATLAS_CELLS}) * 2.0 - 1.0;
  vec2 xz = vec2(oct.x - oct.y, oct.x + oct.y) * 0.5;
  vec3 frameDir = normalize(vec3(xz.x, max(0.0, 1.0 - abs(xz.x) - abs(xz.y)), xz.y));
  vec3 right;
  vec3 up;
  viewBasis(frameDir, right, up);
  l = max(dot(ray, frameDir), 0.15);
  vec3 q = point - ray * (dot(point, frameDir) / l);
  vec2 uv0 = 0.5 + 0.5 * vec2(dot(q, right), dot(q, up));
  vec2 shiftNumerator = 0.5 * vec2(dot(ray, right), dot(ray, up));
  return vec4(l * uv0, shiftNumerator);
}
`;

const cutoutVertexShader = /* glsl */ `${vertexShader}
vec2 cardCorner(int corner) {
  return vec2((corner == 1 || corner == 2) ? 1.0 : 0.0, corner >= 2 ? 1.0 : 0.0);
}

vec2 fallbackUV() {
  #if defined(TANGRAM)
    int triangle = int(aTriCorner.x);
    int corner = int(aTriCorner.y);
    if (triangle >= 2) return vec2(0.0);
    return cardCorner(triangle == 0 || corner == 0 ? corner : corner + 1);
  #elif defined(STRIPS)
    return aPatchCorner.x == 0.0 ? cardCorner(int(aPatchCorner.y)) : vec2(0.0);
  #elif defined(FAR)
    return cardCorner(int(aCorner));
  #elif defined(STAR)
    return aRay < 0.0 || aRay >= 4.0 ? vec2(0.0) : cardCorner(int(aRay));
  #else
    return aCardUV;
  #endif
}

vec4 lookup(int column, int row) {
  return vec4(texelFetch(uCutoutLut, ivec2(column, row), 0)) * (1.0 / 255.0);
}

bool isHemiVertex(ivec2 v) {
  int x = v.x - v.y;
  int z = v.x + v.y - ${LEGACY_CUTOUT_CELLS};
  int y = ${LEGACY_CUTOUT_CELLS} - abs(x) - abs(z);
  return y >= 0 && y * y >= 3 * (x * x + z * z);
}

bool isHemiBasisSubTri(ivec2 subCell, bool upper) {
  ivec2 v0 = subCell;
  ivec2 v1 = subCell + (upper ? ivec2(1, 1) : ivec2(1, 0));
  ivec2 v2 = subCell + (upper ? ivec2(0, 1) : ivec2(1, 1));
  return isHemiVertex(v0) && isHemiVertex(v1) && isHemiVertex(v2);
}

vec2 miterOffset(vec2 uv, vec2 prev, vec2 next, float pad) {
  vec2 a = normalize(uv - prev);
  vec2 b = normalize(next - uv);
  vec2 normalSum = a + b;
  return pad * vec2(normalSum.y, -normalSum.x) / (1.0 + dot(a, b));
}

#ifdef TANGRAM
vec2 tangramVertex(uint packedVertex) {
  return ${TANGRAM_COORD_MIN} + vec2(packedVertex & 255u, packedVertex >> 8u) * (1.5 / 255.0);
}

vec2 tangramUV(int row, float guard, out int activeCount) {
  activeCount = 2;
  if (!uBlend || !uParallax || !uTangramValid || uIsShadow || row >= uTangramRowCount
    || !(guard <= ${MAX_CERTIFIED_CARD_GUARD})) return fallbackUV();
  int triangle = int(aTriCorner.x);
  uvec4 data = texelFetch(uTangramLut, ivec2(6 * (row & ${TANGRAM_TEX_ROWS_PER_SCANLINE - 1}) + triangle, row >> 7), 0);
  activeCount = int(data.w & 7u);
  if (activeCount == 2) return fallbackUV();
  if (triangle >= activeCount) return vec2(0.0);
  int corner = int(aTriCorner.y);
  int previous = (corner + 2) % 3;
  vec2 uv = tangramVertex(data[corner]);
  vec2 prev = tangramVertex(data[previous]);
  vec2 next = tangramVertex(data[(corner + 1) % 3]);
  float guardBin = min(384.0, ceil(1024.0 * max(guard, ${CUTOUT_SEAM_PAD})));
  float pad = guardBin / 1024.0;
  uint mask = data.w >> 3u;
  float incoming = (mask & (1u << uint(previous))) == 0u ? ${CUTOUT_SEAM_PAD} : pad;
  float outgoing = (mask & (1u << uint(corner))) == 0u ? ${CUTOUT_SEAM_PAD} : pad;
  vec2 a = normalize(uv - prev);
  vec2 b = normalize(next - uv);
  if (incoming == outgoing) {
    vec2 sum = a + b;
    return uv + outgoing * vec2(sum.y, -sum.x) / (1.0 + dot(a, b));
  }
  return uv + (outgoing * a - incoming * b) / (a.x * b.y - a.y * b.x);
}

#ifdef TANGRAM_PROBE
  out vec4 vTangramProbe;
  out vec4 vTangramSelection;
#endif
#endif

#if !defined(CARD) && !defined(DEPTH_PASS) && !defined(SCENE_CARD_GUARD)
float referenceGuard(mat3 clipFromCard, mat3 cardFromClip) {
  vec3 w = vec3(clipFromCard[0].z, clipFromCard[1].z, clipFromCard[2].z);
  float span = abs(w.x) + abs(w.y);
  float farW = w.z + span;
  const float rounding = ${guardRounding};
  if (!(w.z - span > rounding * farW) || !(abs(determinant(clipFromCard)) > 0.0)) return 1.0;
  if (uMsaaRadiusPx == 0.0) return 0.0;

  // The maximum inverse Jacobian numerator is attained at a corner of the reference card.
  vec3 x = cardFromClip[0] * (uMsaaRadiusPx / uViewport.z);
  vec3 y = cardFromClip[1] * (uMsaaRadiusPx / uViewport.w);
  float denominator = 1.0 - 2.0 * farW * length(vec2(x.z, y.z));
  if (!(denominator > rounding)) return 1.0;
  float normSquared = 0.0;
  for (int i = 0; i < 4; i++) {
    vec2 corner = 2.0 * vec2(float(i & 1), float(i >> 1)) - 1.0;
    vec2 a = x.xy - corner * x.z;
    vec2 b = y.xy - corner * y.z;
    float aa = dot(a, a), bb = dot(b, b);
    normSquared = max(normSquared, 0.5 * (aa + bb + length(vec2(aa - bb, 2.0 * dot(a, b)))));
  }
  return farW * sqrt(normSquared) / denominator * (1.0 + rounding) + rounding;
}
#endif

#ifndef TANGRAM
vec2 cutoutUV(int cutoutRow, bool pole, float guard, out bool certified) {
  certified = true;
  #if defined(FAR)
    vec4 last = lookup(${LEGACY_FAR_OFFSET + 1}, cutoutRow);
    certified = last.z > 0.0;
    if (!certified) return fallbackUV();
    #ifndef MSAA_GUARD
      if (aCorner >= 2.0) return last.xy * FAR_RANGE + FAR_MIN;
    #endif
    vec4 ab = lookup(${LEGACY_FAR_OFFSET}, cutoutRow);
    vec2 uv = aCorner == 0.0 ? ab.xy : (aCorner == 1.0 ? ab.zw : last.xy);
    #ifdef MSAA_GUARD
      vec2 prev = aCorner == 0.0 ? last.xy : (aCorner == 1.0 ? ab.xy : ab.zw);
      vec2 next = aCorner == 0.0 ? ab.zw : (aCorner == 1.0 ? last.xy : ab.xy);
      return uv * FAR_RANGE + FAR_MIN + miterOffset(uv, prev, next, guard);
    #else
      return uv * FAR_RANGE + FAR_MIN;
    #endif
  #elif defined(STRIPS)
    int row = int(aPatchCorner.x);
    int corner = int(aPatchCorner.y);
    uvec4 raw = texelFetch(uCutoutLut, ivec2(${LEGACY_STRIPS_OFFSET} + (row >> 1), cutoutRow), 0);
    certified = !all(equal(raw, uvec4(255)));
    if (!certified) return fallbackUV();
    vec4 pairs = vec4(raw) * (1.0 / 255.0);
    vec2 x = ((row & 1) == 0 ? pairs.xy : pairs.zw) * BAND_RANGE + BAND_MIN;
    if (x.x >= x.y) return vec2(0.0);
    bool top = corner >= 2;
    float y = float(row + int(top)) / float(${STRIPS_ROWS});
    float pad = max(${CUTOUT_SEAM_PAD}, guard);
    return vec2((corner == 1 || corner == 2) ? x.y + guard : x.x - guard,
      (pole ? y * BAND_RANGE + BAND_MIN : y) + (top ? pad : -pad));
  #elif defined(STAR)
    vec4 data = lookup(${LEGACY_STAR_OFFSET + 4}, cutoutRow);
    certified = data.z > 0.0;
    if (!certified) return fallbackUV();
    vec2 center = data.xy;
    int ray = int(aRay);
    if (ray < 0) return center;
    vec4 radii = lookup(${LEGACY_STAR_OFFSET} + (ray >> 2), cutoutRow);
    float angle = float(ray) * (2.0 * PI / float(${STAR_RAYS}));
    float radius = radii[ray & 3];
    #ifdef MSAA_GUARD
      const float step = 2.0 * PI / float(${STAR_RAYS});
      int before = (ray + ${STAR_RAYS} - 1) % ${STAR_RAYS};
      int after = (ray + 1) % ${STAR_RAYS};
      vec2 neighbors = vec2(
        lookup(${LEGACY_STAR_OFFSET} + (before >> 2), cutoutRow)[before & 3],
        lookup(${LEGACY_STAR_OFFSET} + (after >> 2), cutoutRow)[after & 3]);
      vec2 rise = neighbors * sin(step);
      vec2 run = radius - neighbors * cos(step);
      vec2 extension = sqrt(rise * rise + run * run) / rise;
      radius += (guard / ${STAR_RADIUS_UV}) * max(extension.x, extension.y);
    #endif
    return center + vec2(cos(angle), sin(angle)) * radius * ${STAR_RADIUS_UV};
  #else
    return aCardUV;
  #endif
}
#endif

void main() {
  mat4 treeToWorld = modelMatrix;
  #ifdef USE_INSTANCING
    treeToWorld *= instanceMatrix;
  #endif
  #ifdef DEPTH_PASS
    vec3 worldDir = uShadowLightDir;
  #else
    vec3 worldDir = uViewPosition - treeToWorld[3].xyz;
  #endif
  vec3 localView = transpose(mat3(treeToWorld)) * worldDir;
  vec3 viewDir = vec3(localView.x, max(localView.y, 0.0), localView.z);
  viewDir = dot(viewDir, viewDir) > 0.0 ? normalize(viewDir) : vec3(0.0, 0.0, 1.0);

  vec3 octDir = vec3(localView.x, max(localView.y, 0.0), localView.z);
  float s = abs(octDir.x) + octDir.y + abs(octDir.z);
  vec2 octUV = s > 0.0
    ? 0.5 * (vec2(octDir.x + octDir.z, octDir.z - octDir.x) / s + 1.0) : vec2(1.0);
  vec2 g = clamp(octUV, 0.0, 1.0) * float(${ATLAS_CELLS});
  ivec2 cell = min(ivec2(floor(g)), ivec2(${ATLAS_CELLS - 1}));
  vec2 f = g - vec2(cell);
  bool upper = f.x < f.y;
  #if defined(TANGRAM) || defined(CARD)
    const int subdiv = ${CUTOUT_SUBDIV};
    const int cells = ${CUTOUT_CELLS};
    const int firstStep = 16;
    const int frameShift = 2;
  #else
    const int subdiv = 2;
    const int cells = ${LEGACY_CUTOUT_CELLS};
    const int firstStep = 8;
    const int frameShift = 1;
  #endif
  #ifndef DEPTH_PASS
    int edge = 0;
    int seg = 0;
    float hSum = abs(localView.x) + abs(localView.z);
    if (localView.y < 0.0 && hSum > 0.0) {
      float x = localView.x, z = localView.z;
      edge = x >= 0.0 && z < 0.0 ? 0 : (x > 0.0 && z >= 0.0 ? 1 : (x <= 0.0 && z > 0.0 ? 2 : 3));
      float scaled = (edge == 0 ? x : edge == 3 ? -x : z) * float(cells);
      // Use the same product comparisons as the CPU, independent of reciprocal rounding.
      for (int step = firstStep; step > 0; step >>= 1) {
        int next = seg + step;
        if (next < cells && scaled >= float(next) * hSum) seg = next;
      }
      int frame = seg >> frameShift;
      float start = float(subdiv * frame) * hSum;
      float end = float(subdiv * (frame + 1)) * hSum;
      float frac = scaled == float(seg) * hSum ? float(seg & (subdiv - 1)) / float(subdiv) : scaled == end ? 1.0
        : clamp((scaled - start) / (float(subdiv) * hSum), 0.0, 1.0);
      cell = ivec2(edge == 1 ? ${ATLAS_CELLS - 1} : edge == 3 ? 0 : frame,
                   edge == 0 ? 0 : edge == 2 ? ${ATLAS_CELLS - 1} : frame);
      f = vec2(edge == 1 ? 1.0 : edge == 3 ? 0.0 : frac, edge == 0 ? 0.0 : edge == 2 ? 1.0 : frac);
      upper = (edge == 2 && scaled < float(cells) * hSum) || (edge == 3 && scaled > 0.0);
    }
  #endif
  #ifdef WIREFRAME
    vBarycentric = aBarycentric;
  #endif
  vec3 cardRight;
  vec3 cardUp;
  cardBasis(viewDir, cardRight, cardUp);
  vec3 right = cardRight;
  vec3 up = cardUp;
  float scaleSquared = dot(treeToWorld[0].xyz, treeToWorld[0].xyz);
  #if !defined(WIREFRAME) || (!defined(CARD) && !defined(SCENE_CARD_GUARD))
    // Coverage and shadow depth are evaluated on the reference plane for every method.
    mat4 clipFromTree = projectionMatrix * viewMatrix * treeToWorld;
    vec4 clipRight = clipFromTree * vec4(cardRight * uCardHalfExtent, 0.0);
    vec4 clipUp = clipFromTree * vec4(cardUp * uCardHalfExtent, 0.0);
    mat3 clipFromCard = mat3(clipRight.xyw, clipUp.xyw, clipFromTree[3].xyw);
    mat3 cardFromClip = inverse(clipFromCard);
  #endif
  vec2 uv;
  #ifdef CARD
    uv = aCardUV;
  #else
    #ifdef SCENE_TANGRAM_ROW
      #ifdef USE_INSTANCING
        int row = int(aTangramRow);
      #else
        int row = int(uTangramRow);
      #endif
    #else
      vec2 subGrid = float(subdiv) * g;
      ivec2 subCell = min(ivec2(floor(subGrid)), ivec2(cells - 1));
      vec2 subF = subGrid - vec2(subCell);
      bool subUpper = subF.x < subF.y;
      int row = 2 * (subCell.y * cells + subCell.x) + int(subUpper);
      bool fallback = localView.y < 0.0;
      #ifndef DEPTH_PASS
        #ifdef TANGRAM
          const int upperRowsPerTier = ${TANGRAM_UPPER_ROWS_PER_TIER};
          const int horizonRowsPerTier = ${TANGRAM_HORIZON_ROWS_PER_TIER};
        #else
          const int upperRowsPerTier = ${CUTOUT_TRI_COUNT};
          const int horizonRowsPerTier = ${CUTOUT_HORIZON_TIER_ROWS};
        #endif
        float distanceToTree = length(localView);
        float distanceR = distanceToTree / (scaleSquared * uTreeRadius);
        bool near = distanceR < ${CUTOUT_FAR - CUTOUT_VIEW_EPSILON};
        fallback = !(distanceR ${gpuNearDistance < nearDistance ? '>' : '>='} ${gpuNearDistance}) || isinf(distanceR);
        if (localView.y < 0.0) {
          fallback = fallback || hSum <= 1e-8 || localView.y / distanceToTree < ${CUTOUT_MIN_SIN - CUTOUT_VIEW_EPSILON};
          row = 2 * upperRowsPerTier + (near ? horizonRowsPerTier : 0) + edge * cells + seg;
        } else if (near) {
          #ifdef TANGRAM
            row += (uNearSplitInvDist > 0.0 && 1.0 / distanceR > uNearSplitInvDist) ? ${TANGRAM_TOTAL_ROWS} : upperRowsPerTier;
          #else
            row += upperRowsPerTier;
          #endif
        }
      #endif
    #endif
    float guard = 0.0;
    #if defined(DEPTH_PASS)
      #ifdef TANGRAM
        row = uTangramRowCount;
      #endif
    #elif defined(SCENE_CARD_GUARD) && defined(USE_INSTANCING)
      guard = aCardGuard;
    #elif defined(SCENE_CARD_GUARD)
      guard = uCardGuard;
    #else
      guard = referenceGuard(clipFromCard, cardFromClip);
    #endif
    #ifdef TANGRAM
      #ifndef SCENE_TANGRAM_ROW
        if (fallback) row = uTangramRowCount;
      #endif
      bool appended = row >= ${TANGRAM_TOTAL_ROWS} && row < uTangramRowCount;
      int child = (appended ? row - ${TANGRAM_TOTAL_ROWS} : row) % ${TANGRAM_UPPER_ROWS_PER_TIER};
      ivec2 childCell = ivec2((child >> 1) % cells, (child >> 1) / cells);
      ivec2 part = childCell & ivec2(1);
      bool parentUpper = part.x == part.y ? (child & 1) != 0 : part.x < part.y;
      bool pole = (row < ${TANGRAM_UPPER_ROWS} || appended) && isHemiBasisSubTri(childCell >> 1, parentUpper);
      int activeCount;
      uv = tangramUV(row, guard, activeCount);
      if (activeCount > 2 && pole) viewBasis(viewDir, right, up);
      #ifdef TANGRAM_PROBE
        vTangramProbe = vec4(uv, float(row), float(activeCount));
        float frameTri = float(2 * (cell.y * ${ATLAS_CELLS} + cell.x) + int(upper));
        vTangramSelection = vec4(float(activeCount > 2 && pole), frameTri, f);
      #endif
    #else
      bool pole = !fallback && localView.y >= 0.0 && isHemiBasisSubTri(subCell, subUpper);
      bool certified = false;
      fallback = fallback || !(guard <= ${MAX_CERTIFIED_CARD_GUARD});
      uv = fallback ? fallbackUV() : cutoutUV(row, pole, guard, certified);
      if (certified && pole) viewBasis(viewDir, right, up);
    #endif
  #endif
  vec2 square = uv * 2.0 - 1.0;
  vec3 point = right * square.x + up * square.y;
  vec4 viewPosition = viewMatrix * treeToWorld * vec4(point * uCardHalfExtent, 1.0);
  gl_Position = projectionMatrix * viewPosition;

  #ifndef WIREFRAME
    vFrameA = vec2(cell);
    vFrameB = vec2(cell) + (upper ? vec2(1.0, 1.0) : vec2(1.0, 0.0));
    vFrameC = vec2(cell) + (upper ? vec2(0.0, 1.0) : vec2(1.0, 1.0));
    vWeights = upper ? vec3(1.0 - f.y, f.x, f.y - f.x) : vec3(1.0 - f.x, f.x - f.y, f.y);
    vCardFromClip = cardFromClip;
    vCardRight = cardRight;
    vCardUp = cardUp;
    #ifdef DEPTH_PASS
      vEye = normalize(localView);
      vCardDepth = vec3(clipRight.z, clipUp.z, clipFromTree[3].z);
    #else
      vEye = localView / (scaleSquared * uCardHalfExtent);
      vFogDepth = -viewPosition.z;
      vLocalToWorld = mat3(treeToWorld);
      #ifdef USE_INSTANCING
        float seed = fract(sin(dot(treeToWorld[3].xz, vec2(12.9898, 78.233))) * 43758.5453);
        vInstanceValue = mix(0.92, 1.08, seed);
      #else
        vInstanceValue = 1.0;
      #endif
    #endif
  #endif
}
`;

const coverageGLSL = /* glsl */ `
uniform sampler2D uAlbedoAtlas;
uniform sampler2D uNormalDepthAtlas;
uniform bool uBlend;
uniform bool uAlphaToCoverage;
uniform bool uParallax;
flat in vec3 vWeights;
flat in vec2 vFrameA;
flat in vec2 vFrameB;
flat in vec2 vFrameC;
uniform vec4 uViewport;
flat in mat3 vCardFromClip;
flat in vec3 vCardRight;
flat in vec3 vCardUp;
flat in vec3 vEye;
${basisGLSL}
${projectFrameGLSL}

vec3 cardCoordinate() {
  vec2 ndc = (gl_FragCoord.xy - uViewport.xy) / uViewport.zw * 2.0 - 1.0;
  return vCardFromClip * vec3(ndc, 1.0);
}

vec2 atlasUV(vec2 frame, vec2 tileUV) {
  const float gutter = ${TILE_GUTTER}.0 / ${TILE_SIZE}.0;
  return (frame + clamp(tileUV, gutter, 1.0 - gutter)) / ${ATLAS_GRID}.0;
}

bool outsideTile(vec2 uv) {
  return any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)));
}

void addFrame(vec2 frame, vec4 ray, float l, float weight, inout vec4 color, inout vec3 normal) {
  if (weight <= 0.0) return;
  vec2 uv = ray.xy / l;
  if (outsideTile(uv)) return;
  if (uParallax) {
    float depth = texture(uNormalDepthAtlas, atlasUV(frame, uv)).a * 2.0 - 1.0;
    const float maxShift = ${MAX_PARALLAX_SHIFT.toFixed(3)};
    uv += clamp(ray.zw / l * depth, vec2(-maxShift), vec2(maxShift));
    if (outsideTile(uv)) return;
  }
  vec2 sampleUV = atlasUV(frame, uv);
  vec4 albedo = texture(uAlbedoAtlas, sampleUV);
  float coverage = albedo.a * weight;
  color.a += coverage;
  #ifndef DEPTH_PASS
    if (coverage == 0.0) return;
    color.rgb += albedo.rgb * coverage;
    normal += (texture(uNormalDepthAtlas, sampleUV).rgb * 2.0 - 1.0) * coverage;
  #endif
}

vec4 coveredSample(vec3 card, out vec3 normal) {
  vec2 square = card.xy / card.z;
  if (outsideTile(0.5 + 0.5 * square)) discard;
  vec3 point = vCardRight * square.x + vCardUp * square.y;
  #ifdef DEPTH_PASS
    vec3 ray = vEye;
  #else
    vec3 ray = vEye - point;
  #endif
  vec3 weights = vWeights;
  if (!uBlend) {
    weights = weights.x >= weights.y && weights.x >= weights.z ? vec3(1.0, 0.0, 0.0)
      : (weights.y >= weights.z ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
  }
  normal = vec3(0.0);
  vec4 color = vec4(0.0);
  float l;
  vec4 projected;
  if (weights.x > 0.0) {
    projected = projectFrame(vFrameA, point, ray, l);
    addFrame(vFrameA, projected, l, weights.x, color, normal);
  }
  if (weights.y > 0.0) {
    projected = projectFrame(vFrameB, point, ray, l);
    addFrame(vFrameB, projected, l, weights.y, color, normal);
  }
  if (weights.z > 0.0) {
    projected = projectFrame(vFrameC, point, ray, l);
    addFrame(vFrameC, projected, l, weights.z, color, normal);
  }
  #ifdef DEPTH_PASS
    if (color.a < ${ALPHA_CUTOFF.toFixed(2)}) discard;
  #else
    if (color.a < (uBlend && uAlphaToCoverage ? ${A2C_ALPHA_MIN.toFixed(2)} : ${ALPHA_CUTOFF.toFixed(2)})) discard;
    color.rgb /= color.a;
    normal /= color.a;
  #endif
  return color;
}
`;

const fragmentShader = /* glsl */ `
out vec4 outColor;
uniform vec3 uFogColor;
uniform vec2 uFogRange;
uniform vec3 uSunDirection;
uniform vec3 uLodTint;
in float vFogDepth;
flat in float vInstanceValue;
flat in mat3 vLocalToWorld;
${coverageGLSL}

void main() {
  vec3 normal;
  vec4 albedo = coveredSample(cardCoordinate(), normal);
  vec3 worldNormal = vLocalToWorld * normal;
  vec3 n = dot(worldNormal, worldNormal) > 1e-8 ? normalize(worldNormal) : vec3(0.0, 0.0, 1.0);
  float sun = max(dot(n, uSunDirection), 0.0);
  vec3 hemisphere = mix(vec3(0.40, 0.38, 0.32), vec3(0.76, 0.81, 0.88), n.y * 0.5 + 0.5);
  vec3 color = albedo.rgb * (hemisphere + vec3(1.0, 0.92, 0.76) * sun * 0.67) * vInstanceValue;
  color = mix(color, uLodTint, max(uLodTint.r, max(uLodTint.g, uLodTint.b)) > 0.0 ? 0.52 : 0.0);
  float fog = smoothstep(uFogRange.x, uFogRange.y, vFogDepth);
  outColor = linearToOutputTexel(vec4(mix(color, uFogColor, fog), 1.0));
  if (uBlend && uAlphaToCoverage) outColor.a = smoothstep(${A2C_ALPHA_MIN.toFixed(2)}, 0.63, albedo.a);
}
`;

const depthShader = /* glsl */ `
out vec4 outColor;
flat in vec3 vCardDepth;
#include <packing>
${coverageGLSL}
void main() {
  vec3 normal;
  vec3 card = cardCoordinate();
  coveredSample(card, normal);
  outColor = packDepthToRGBA(dot(vCardDepth, card) * 0.5 + 0.5);
}
`;

const wireframeShader = /* glsl */ `
out vec4 outColor;
in vec3 vBarycentric;
uniform vec3 uWireColor;
uniform vec3 uWireHaloColor;
uniform float uWireOpacity;
void main() {
  vec3 dx = dFdx(vBarycentric);
  vec3 dy = dFdy(vBarycentric);
  vec3 distancePx = vBarycentric / max(sqrt(dx * dx + dy * dy), vec3(1e-8));
  float d = min(distancePx.x, min(distancePx.y, distancePx.z));
  float core = 1.0 - smoothstep(0.45, 1.45, d);
  float halo = (1.0 - core) * 0.55 * (1.0 - smoothstep(1.55, 2.50, d));
  float alpha = core + halo;
  if (alpha <= 0.0) discard;
  outColor = linearToOutputTexel(vec4((uWireColor * core + uWireHaloColor * halo) / alpha, alpha * uWireOpacity));
}
`;

export function prepareTangramLut(asset: TreeAsset) {
  const texture = asset.tangramLut;
  if (!texture || texture.type === THREE.UnsignedShortType) return texture;
  const width = 6 * TANGRAM_TEX_ROWS_PER_SCANLINE;
  const height = Math.ceil(asset.tangramRows.length / TANGRAM_TEX_ROWS_PER_SCANLINE);
  const data = new Uint16Array(width * height * 4);
  for (const [rowIndex, row] of asset.tangramRows.entries()) {
    const masks = tangramGuardMasks(row);
    const vertices = row.vertices.map(([x, y]) =>
      Math.round((x - TANGRAM_COORD_MIN) / TANGRAM_COORD_STEP)
      | (Math.round((y - TANGRAM_COORD_MIN) / TANGRAM_COORD_STEP) << 8));
    for (let triangle = 0; triangle < 6; triangle++) {
      const offset = (rowIndex * 6 + triangle) * 4;
      const indices = row.triangles[triangle];
      if (indices) {
        data[offset] = vertices[indices[0]];
        data[offset + 1] = vertices[indices[1]];
        data[offset + 2] = vertices[indices[2]];
      }
      data[offset + 3] = row.valid ? row.triCount | ((masks[triangle] ?? 0) << 3) : 2;
    }
  }
  // The certified payload stays compact on disk. A draw fetches three UVs and the guard flags together.
  texture.image = { data, width, height };
  texture.type = THREE.UnsignedShortType;
  texture.internalFormat = 'RGBA16UI';
  texture.needsUpdate = true;
  return texture;
}

export function createImpostorUniforms(asset: TreeAsset, viewPosition: THREE.Vector3, hasMsaa: boolean) {
  const sunDirection = { value: new THREE.Vector3(-0.45, 0.76, 0.47).normalize() };
  return {
    uViewPosition: { value: viewPosition },
    uCardHalfExtent: { value: asset.cardHalfExtent },
    uTreeRadius: { value: asset.radius },
    uCutoutLut: { value: asset.cutoutLut },
    uTangramLut: { value: prepareTangramLut(asset) },
    uTangramRowCount: { value: asset.tangramRows.length },
    uNearSplitInvDist: { value: asset.nearSplitR ? 1 / asset.nearSplitR : 0 },
    uTangramValid: { value: asset.tangramAssetValid },
    uAlbedoAtlas: { value: asset.albedoAtlas },
    uNormalDepthAtlas: { value: asset.normalDepthAtlas },
    uBlend: { value: true },
    uAlphaToCoverage: { value: hasMsaa },
    uParallax: { value: true },
    uLodTint: { value: new THREE.Color(0) },
    uSunDirection: sunDirection,
    uShadowLightDir: sunDirection,
    uFogColor: { value: new THREE.Color(0x111622) },
    uFogRange: { value: new THREE.Vector2(90, 490) },
  };
}

type ImpostorUniforms = ReturnType<typeof createImpostorUniforms>;

const standardAngleTargets = new WeakMap<WebGLRenderingContext | WebGL2RenderingContext, boolean>();

function hasStandardAngleTargets(gl: WebGLRenderingContext | WebGL2RenderingContext) {
  let standard = standardAngleTargets.get(gl);
  if (standard === undefined) {
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL);
    standard = typeof renderer === 'string' && /ANGLE.*Direct3D11.*vs_(?:4_1|5_0)\b/i.test(renderer);
    standardAngleTargets.set(gl, standard);
  }
  return standard;
}

export function defaultFramebufferMsaaRadius(renderer: THREE.WebGLRenderer, samples: number) {
  const gl = renderer.getContext();
  if (samples !== 4 || !hasStandardAngleTargets(gl)) return msaaGuardRadius(samples);
  const viewport = renderer.getViewport(new THREE.Vector4());
  const clearColor = renderer.getClearColor(new THREE.Color());
  const clearAlpha = renderer.getClearAlpha();
  // The polygon fits inside 0.405 px even with D3D11's 1/256-pixel vertex snapping.
  const geometry = new THREE.CircleGeometry(0.399, 32);
  const material = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false, depthTest: false, depthWrite: false });
  const scene = new THREE.Scene();
  scene.add(new THREE.Mesh(geometry, material));
  const camera = new THREE.OrthographicCamera(-0.5, 0.5, 0.5, -0.5, 0, 2);
  camera.position.z = 1;
  const pixel = new Uint8Array(4);
  try {
    renderer.setViewport(0, 0, 1, 1);
    renderer.setClearColor(0, 1);
    renderer.render(scene, camera);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    // Full red means every sample lies inside the polygon on this context's actual default target.
    return msaaGuardRadius(samples, pixel[0] === 255);
  } finally {
    renderer.setViewport(viewport);
    renderer.setClearColor(clearColor, clearAlpha);
    geometry.dispose();
    material.dispose();
  }
}

export function createImpostorMaterial(method: ImpostorMethod, uniforms: ImpostorUniforms,
  defaultFramebufferSamples?: number, sceneCardGuard?: { value: number }, sceneTangramRow?: { value: number }): THREE.ShaderMaterial {
  const viewport = new THREE.Vector4();
  const radius = { value: 0 };
  const guard = method !== 'card' && uniforms.uAlphaToCoverage.value;
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: {
      ...uniforms, uViewport: { value: viewport }, uMsaaRadiusPx: radius, uIsShadow: { value: false },
      ...(sceneCardGuard ? { uCardGuard: sceneCardGuard } : {}),
      ...(sceneTangramRow ? { uTangramRow: sceneTangramRow } : {}),
    },
    vertexShader: cutoutVertexShader, fragmentShader, side: THREE.DoubleSide,
    alphaToCoverage: uniforms.uAlphaToCoverage.value,
    defines: {
      [methodDefines[method]]: 1, ...(guard ? { MSAA_GUARD: 1 } : {}),
      ...(sceneCardGuard ? { SCENE_CARD_GUARD: 1 } : {}),
      ...(sceneTangramRow ? { SCENE_TANGRAM_ROW: 1 } : {}),
    },
  });
  material.onBeforeRender = renderer => {
    renderer.getCurrentViewport(viewport);
    if (method !== 'card' && !sceneCardGuard) {
      const gl = renderer.getContext();
      const target = renderer.getRenderTarget();
      const samples = target || defaultFramebufferSamples === undefined ? gl.getParameter(gl.SAMPLES) as number : defaultFramebufferSamples;
      radius.value = msaaGuardRadius(samples, target !== null && samples === 4 && hasStandardAngleTargets(gl));
    }
    material.uniformsNeedUpdate = true;
  };
  return material;
}

export function createImpostorDepthMaterial(method: ImpostorMethod, uniforms: ImpostorUniforms): THREE.ShaderMaterial {
  const viewport = new THREE.Vector4();
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: { ...uniforms, uViewport: { value: viewport }, uIsShadow: { value: true } },
    vertexShader: cutoutVertexShader, fragmentShader: depthShader, side: THREE.DoubleSide,
    defines: { [methodDefines[method]]: 1, DEPTH_PASS: 1 },
  });
  material.onBeforeRender = renderer => {
    renderer.getCurrentViewport(viewport);
    material.uniformsNeedUpdate = true;
  };
  return material;
}

export function createImpostorWireframe(method: ImpostorMethod, source: THREE.BufferGeometry, uniforms: ImpostorUniforms,
  sceneCardGuard: { value: number }, sceneTangramRow?: { value: number }) {
  const wireGeometry = source.index ? source.toNonIndexed() : source.clone();
  if (!wireGeometry.hasAttribute('aBarycentric')) {
    const barycentric = new Float32Array(wireGeometry.getAttribute('position').count * 3);
    for (let vertex = 0; vertex < barycentric.length / 3; vertex++) barycentric[vertex * 3 + vertex % 3] = 1;
    wireGeometry.setAttribute('aBarycentric', new THREE.Float32BufferAttribute(barycentric, 3));
  }
  wireGeometry.boundingBox = source.boundingBox!.clone();
  wireGeometry.boundingSphere = source.boundingSphere!.clone();
  const wire = new THREE.Mesh(wireGeometry, new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: cutoutVertexShader, fragmentShader: wireframeShader, side: THREE.DoubleSide,
    uniforms: {
      ...uniforms, uWireColor: { value: new THREE.Color(WIREFRAME_COLORS.dark[method]) },
      uWireHaloColor: { value: new THREE.Color(WIREFRAME_HALO_COLORS.dark) },
      uWireOpacity: { value: 1 }, uCardGuard: sceneCardGuard, uIsShadow: { value: false },
      ...(sceneTangramRow ? { uTangramRow: sceneTangramRow } : {}),
    },
    defines: {
      [methodDefines[method]]: 1, WIREFRAME: 1, SCENE_CARD_GUARD: 1,
      ...(sceneTangramRow ? { SCENE_TANGRAM_ROW: 1 } : {}),
      ...(method !== 'card' && uniforms.uAlphaToCoverage.value ? { MSAA_GUARD: 1 } : {}),
    },
    transparent: true, forceSinglePass: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  }));
  wire.renderOrder = 1;
  return wire;
}
