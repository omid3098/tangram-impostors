import * as THREE from 'three';
import {
  A2C_ALPHA_MIN, ALPHA_CUTOFF, ATLAS_CELLS, ATLAS_GRID, CUTOUT_CELLS, CUTOUT_FAR, CUTOUT_HORIZON_TIER_ROWS, CUTOUT_MIN_SIN,
  CUTOUT_NEAR, CUTOUT_SEAM_PAD, CUTOUT_TRI_COUNT, CUTOUT_UPPER_ROWS, CUTOUT_VIEW_EPSILON, MAX_CERTIFIED_CARD_GUARD,
  MAX_PARALLAX_SHIFT, STAR_RADIUS_UV, STAR_RAYS, STRIPS_ROWS,
  TANGRAM_BAND_MAX, TANGRAM_BAND_MIN, TANGRAM_FAR_MAX, TANGRAM_FAR_MIN,
  TILE_GUTTER, TILE_SIZE, type SingleMethodId, type ThemeId, type TreeAsset,
} from '../core/types';
import { FAR_OFFSET, msaaSampleGuard, STAR_OFFSET, STRIPS_OFFSET } from '../core/cutout-layout';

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

function patchGeometry(method: 'tangram' | 'strips', patches: number, cardHalfExtent: number): THREE.BufferGeometry {
  const corners: number[] = [];
  const indices: number[] = [];
  for (let patch = 0; patch < patches; patch++) {
    const base = patch * 4;
    for (let corner = 0; corner < 4; corner++) corners.push(patch, corner);
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return geometry(method, 'aPatchCorner', corners, 2, indices, cardHalfExtent);
}

export const createTangram6Geometry = (cardHalfExtent: number) => patchGeometry('tangram', 3, cardHalfExtent);
export const createStrips16Geometry = (cardHalfExtent: number) => patchGeometry('strips', STRIPS_ROWS, cardHalfExtent);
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
uniform float uCardHalfExtent;
uniform float uTreeRadius;
uniform vec3 uViewPosition;
uniform vec3 uShadowLightDir;
#ifdef MSAA_GUARD
  #if defined(SCENE_CARD_GUARD) && defined(USE_INSTANCING)
    in float aCardGuard;
  #elif defined(SCENE_CARD_GUARD)
    uniform float uCardGuard;
  #else
    uniform float uSampleGuard;
  #endif
#endif
const float PI = 3.141592653589793;
const float BAND_MIN = ${TANGRAM_BAND_MIN};
const float BAND_RANGE = ${TANGRAM_BAND_MAX - TANGRAM_BAND_MIN};
const float FAR_MIN = ${TANGRAM_FAR_MIN};
const float FAR_RANGE = ${TANGRAM_FAR_MAX - TANGRAM_FAR_MIN};

#if defined(TANGRAM) || defined(STRIPS)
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
  #if defined(TANGRAM) || defined(STRIPS)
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
  int z = v.x + v.y - ${CUTOUT_CELLS};
  int y = ${CUTOUT_CELLS} - abs(x) - abs(z);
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

vec2 cutoutUV(int cutoutRow, bool pole, float guard, out bool certified) {
  certified = true;
  #ifdef TANGRAM
    int patchIndex = int(aPatchCorner.x);
    int corner = int(aPatchCorner.y);
    uvec4 rawY = texelFetch(uCutoutLut, ivec2(0, cutoutRow), 0);
    certified = rawY.w > 0u;
    if (!certified) return fallbackUV();
    uvec4 rawEnds = texelFetch(uCutoutLut, ivec2(patchIndex + 1, cutoutRow), 0);
    uint y0Code = rawY[patchIndex];
    uint y1Code = rawY[patchIndex + 1];
    bool bottomApex = rawEnds.x == rawEnds.y;
    bool topApex = rawEnds.z == rawEnds.w;
    if (y1Code <= y0Code || (bottomApex && topApex)) return vec2(0.0);
    const float bandScale = BAND_RANGE / 255.0;
    float y0 = float(y0Code) * bandScale + BAND_MIN;
    float y1 = float(y1Code) * bandScale + BAND_MIN;
    vec4 ends = vec4(rawEnds) * bandScale + BAND_MIN;
    // Let adjacent edges overlap across subpixel rasterizer rounding at T-junctions.
    float pad = max(${CUTOUT_SEAM_PAD}, guard);
    if (bottomApex || topApex) {
      vec2 p0 = vec2(ends.x, y0);
      vec2 p1 = bottomApex ? vec2(ends.w, y1) : vec2(ends.y, y0);
      vec2 p2 = vec2(ends.z, y1);
      // Both copies of an apex use the same neighbors, even with the sample guard.
      int vertex = bottomApex ? max(0, corner - 1) : min(corner, 2);
      vec2 uv = vertex == 0 ? p0 : (vertex == 1 ? p1 : p2);
      vec2 prev = vertex == 0 ? p2 : (vertex == 1 ? p0 : p1);
      vec2 next = vertex == 0 ? p1 : (vertex == 1 ? p2 : p0);
      return uv + miterOffset(uv, prev, next, pad);
    }
    if (rawEnds.z + rawEnds.w > rawEnds.x + rawEnds.y) corner = (corner + 1) & 3;
    bool top = corner >= 2;
    vec2 edge = top ? ends.zw : ends.xy;
    vec2 opposite = top ? ends.xy : ends.zw;
    vec2 slope = (edge - opposite) / (y1 - y0);
    edge += slope * pad;
    #ifdef MSAA_GUARD
      edge += vec2(-1.0, 1.0) * guard * sqrt(1.0 + slope * slope);
    #endif
    float midpoint = 0.5 * (edge.x + edge.y);
    return vec2((corner == 1 || corner == 2) ? max(edge.y, midpoint) : min(edge.x, midpoint),
      top ? y1 + pad : y0 - pad);
  #elif defined(FAR)
    vec4 last = lookup(${FAR_OFFSET + 1}, cutoutRow);
    certified = last.z > 0.0;
    if (!certified) return fallbackUV();
    #ifndef MSAA_GUARD
      if (aCorner >= 2.0) return last.xy * FAR_RANGE + FAR_MIN;
    #endif
    vec4 ab = lookup(${FAR_OFFSET}, cutoutRow);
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
    uvec4 raw = texelFetch(uCutoutLut, ivec2(${STRIPS_OFFSET} + (row >> 1), cutoutRow), 0);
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
    vec4 data = lookup(${STAR_OFFSET + 4}, cutoutRow);
    certified = data.z > 0.0;
    if (!certified) return fallbackUV();
    vec2 center = data.xy;
    int ray = int(aRay);
    if (ray < 0) return center;
    vec4 radii = lookup(${STAR_OFFSET} + (ray >> 2), cutoutRow);
    float angle = float(ray) * (2.0 * PI / float(${STAR_RAYS}));
    float radius = radii[ray & 3];
    #ifdef MSAA_GUARD
      const float step = 2.0 * PI / float(${STAR_RAYS});
      int before = (ray + ${STAR_RAYS} - 1) % ${STAR_RAYS};
      int after = (ray + 1) % ${STAR_RAYS};
      vec2 neighbors = vec2(
        lookup(${STAR_OFFSET} + (before >> 2), cutoutRow)[before & 3],
        lookup(${STAR_OFFSET} + (after >> 2), cutoutRow)[after & 3]);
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

  float s = abs(viewDir.x) + viewDir.y + abs(viewDir.z);
  vec2 oct = vec2(viewDir.x, viewDir.z) / max(s, 1e-5);
  vec2 octUV = vec2(0.5 * (oct.x + oct.y + 1.0), 0.5 * (oct.y - oct.x + 1.0));
  vec2 g = clamp(octUV, 0.0, 1.0) * float(${ATLAS_CELLS});
  ivec2 cell = min(ivec2(floor(g)), ivec2(${ATLAS_CELLS - 1}));
  vec2 f = g - vec2(cell);
  bool upper = f.x < f.y;
  #ifndef DEPTH_PASS
    int edge = 0;
    int seg = 0;
    float hSum = abs(localView.x) + abs(localView.z);
    if (localView.y < 0.0 && hSum > 0.0) {
      float x = localView.x, z = localView.z;
      edge = x >= 0.0 && z < 0.0 ? 0 : (x > 0.0 && z >= 0.0 ? 1 : (x <= 0.0 && z > 0.0 ? 2 : 3));
      float scaled = (edge == 0 ? x : edge == 3 ? -x : z) * float(${CUTOUT_CELLS});
      // Use the same product comparisons as the CPU, independent of reciprocal rounding.
      for (int step = 8; step > 0; step >>= 1) {
        int next = seg + step;
        if (next < ${CUTOUT_CELLS} && scaled >= float(next) * hSum) seg = next;
      }
      int frame = seg >> 1;
      float start = float(2 * frame) * hSum;
      float end = float(2 * (frame + 1)) * hSum;
      float frac = scaled == float(seg) * hSum ? 0.5 * float(seg & 1) : scaled == end ? 1.0
        : clamp((scaled - start) / (2.0 * hSum), 0.0, 1.0);
      cell = ivec2(edge == 1 ? ${ATLAS_CELLS - 1} : edge == 3 ? 0 : frame,
                   edge == 0 ? 0 : edge == 2 ? ${ATLAS_CELLS - 1} : frame);
      f = vec2(edge == 1 ? 1.0 : edge == 3 ? 0.0 : frac, edge == 0 ? 0.0 : edge == 2 ? 1.0 : frac);
      upper = (edge == 2 && scaled < float(${CUTOUT_CELLS}) * hSum) || (edge == 3 && scaled > 0.0);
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
  #ifndef WIREFRAME
    // Coverage and shadow depth are evaluated on the reference plane for every method.
    mat4 clipFromTree = projectionMatrix * viewMatrix * treeToWorld;
    vec4 clipRight = clipFromTree * vec4(cardRight * uCardHalfExtent, 0.0);
    vec4 clipUp = clipFromTree * vec4(cardUp * uCardHalfExtent, 0.0);
  #endif
  vec2 uv;
  #ifdef CARD
    uv = aCardUV;
  #else
    vec2 subGrid = 2.0 * g;
    ivec2 subCell = min(ivec2(floor(subGrid)), ivec2(${CUTOUT_CELLS - 1}));
    vec2 subF = subGrid - vec2(subCell);
    bool subUpper = subF.x < subF.y;
    int row = 2 * (subCell.y * ${CUTOUT_CELLS} + subCell.x) + int(subUpper);
    bool fallback = localView.y < 0.0;
    #ifndef DEPTH_PASS
      float radiusScaled = scaleSquared * uTreeRadius;
      float distanceSquared = dot(localView, localView);
      bool near = distanceSquared < radiusScaled * radiusScaled * ${(CUTOUT_FAR - CUTOUT_VIEW_EPSILON) ** 2};
      fallback = distanceSquared < radiusScaled * radiusScaled * ${(CUTOUT_NEAR - CUTOUT_VIEW_EPSILON) ** 2};
      if (localView.y < 0.0) {
        fallback = fallback || hSum <= 1e-8 || localView.y / sqrt(distanceSquared) < ${CUTOUT_MIN_SIN - CUTOUT_VIEW_EPSILON};
        row = ${CUTOUT_UPPER_ROWS} + (near ? ${CUTOUT_HORIZON_TIER_ROWS} : 0) + edge * ${CUTOUT_CELLS} + seg;
      } else if (near) {
        row += ${CUTOUT_TRI_COUNT};
      }
    #endif
    bool pole = !fallback && localView.y >= 0.0 && isHemiBasisSubTri(subCell, subUpper);
    bool certified = false;
    float guard = 0.0;
    #ifdef MSAA_GUARD
      #if defined(SCENE_CARD_GUARD) && defined(USE_INSTANCING)
        guard = aCardGuard;
      #elif defined(SCENE_CARD_GUARD)
        guard = uCardGuard;
      #else
        // Bound off-center MSAA sample displacement using the farthest corner's clip W.
        float invExtent = inversesqrt(scaleSquared) / uCardHalfExtent;
        float isPerspective = -projectionMatrix[2].w;
        float farW = clipFromTree[3].w + abs(clipRight.w) + abs(clipUp.w);
        float extentLocal = scaleSquared * uCardHalfExtent;
        float cardDistanceSquared = localView.y < 0.0 ? dot(localView.xz, localView.xz) : distanceSquared;
        float planeTilt = 1.0 + isPerspective * extentLocal * extentLocal / max(cardDistanceSquared, 1e-8);
        guard = uSampleGuard * farW * invExtent * planeTilt;
      #endif
      fallback = fallback || guard > ${MAX_CERTIFIED_CARD_GUARD};
    #endif
    uv = fallback ? fallbackUV() : cutoutUV(row, pole, guard, certified);
    if (certified && pole) viewBasis(viewDir, right, up);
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
    vCardFromClip = inverse(mat3(clipRight.xyw, clipUp.xyw, clipFromTree[3].xyw));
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
uniform float uWireOpacity;
void main() {
  vec3 width = fwidth(vBarycentric);
  vec3 inside = smoothstep(width * 0.35, width * 1.65, vBarycentric);
  float alpha = 1.0 - min(inside.x, min(inside.y, inside.z));
  if (alpha <= 0.0) discard;
  outColor = linearToOutputTexel(vec4(uWireColor, alpha * uWireOpacity));
}
`;

export function createImpostorUniforms(asset: TreeAsset, viewPosition: THREE.Vector3, hasMsaa: boolean) {
  const sunDirection = { value: new THREE.Vector3(-0.45, 0.76, 0.47).normalize() };
  return {
    uViewPosition: { value: viewPosition },
    uCardHalfExtent: { value: asset.cardHalfExtent },
    uTreeRadius: { value: asset.radius },
    uCutoutLut: { value: asset.cutoutLut },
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

export function createImpostorMaterial(method: ImpostorMethod, uniforms: ImpostorUniforms,
  defaultFramebufferSamples?: number, sceneCardGuard?: { value: number }): THREE.ShaderMaterial {
  const viewport = new THREE.Vector4();
  const sampleGuard = { value: 0 };
  const guard = method !== 'card' && uniforms.uAlphaToCoverage.value;
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: {
      ...uniforms, uViewport: { value: viewport }, uSampleGuard: sampleGuard,
      ...(sceneCardGuard ? { uCardGuard: sceneCardGuard } : {}),
    },
    vertexShader: cutoutVertexShader, fragmentShader, side: THREE.DoubleSide,
    alphaToCoverage: uniforms.uAlphaToCoverage.value,
    defines: {
      [methodDefines[method]]: 1, ...(guard ? { MSAA_GUARD: 1 } : {}),
      ...(sceneCardGuard ? { SCENE_CARD_GUARD: 1 } : {}),
    },
  });
  material.onBeforeRender = (renderer, _scene, camera) => {
    renderer.getCurrentViewport(viewport);
    if (guard && !sceneCardGuard) {
      let samples = defaultFramebufferSamples;
      if (samples === undefined || renderer.getRenderTarget()) {
        const gl = renderer.getContext();
        samples = gl.getParameter(gl.SAMPLES) as number;
      }
      sampleGuard.value = msaaSampleGuard(samples, viewport.z, viewport.w, camera.projectionMatrix.elements);
    }
    material.uniformsNeedUpdate = true;
  };
  return material;
}

export function createImpostorDepthMaterial(method: ImpostorMethod, uniforms: ImpostorUniforms): THREE.ShaderMaterial {
  const viewport = new THREE.Vector4();
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: { ...uniforms, uViewport: { value: viewport } },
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
  sceneCardGuard: { value: number }) {
  const wireGeometry = source.toNonIndexed();
  wireGeometry.boundingBox = source.boundingBox!.clone();
  wireGeometry.boundingSphere = source.boundingSphere!.clone();
  const barycentric = new Float32Array(wireGeometry.getAttribute('position').count * 3);
  for (let vertex = 0; vertex < barycentric.length / 3; vertex++) barycentric[vertex * 3 + vertex % 3] = 1;
  wireGeometry.setAttribute('aBarycentric', new THREE.Float32BufferAttribute(barycentric, 3));
  const wire = new THREE.Mesh(wireGeometry, new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: cutoutVertexShader, fragmentShader: wireframeShader, side: THREE.DoubleSide,
    uniforms: {
      ...uniforms, uWireColor: { value: new THREE.Color(WIREFRAME_COLORS.dark[method]) },
      uWireOpacity: { value: 1 }, uCardGuard: sceneCardGuard,
    },
    defines: {
      [methodDefines[method]]: 1, WIREFRAME: 1, SCENE_CARD_GUARD: 1,
      ...(method !== 'card' && uniforms.uAlphaToCoverage.value ? { MSAA_GUARD: 1 } : {}),
    },
    transparent: true, forceSinglePass: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  }));
  wire.renderOrder = 1;
  return wire;
}
