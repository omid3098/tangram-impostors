import {
  ATLAS_CERT_BLOCK, ATLAS_SIZE, CUTOUT_SEAM_PAD, FAR_LUT_WIDTH, MAX_CERTIFIED_CARD_GUARD, STAR_RADIUS_UV, STAR_RAYS,
  STRIPS_LUT_WIDTH, STRIPS_ROWS, TANGRAM_BAND_MAX, TANGRAM_BAND_MIN, TANGRAM_FAR_MAX,
  TANGRAM_FAR_MIN, TANGRAM_LUT_WIDTH, TILE_SIZE, type CutoutPoint, type CutoutPolygon, type CutoutShapes,
} from './types';

export type CutoutTriangle = [CutoutPoint, CutoutPoint, CutoutPoint];

export const BAND_SCALE = (TANGRAM_BAND_MAX - TANGRAM_BAND_MIN) / 255;
export const FAR_SCALE = (TANGRAM_FAR_MAX - TANGRAM_FAR_MIN) / 255;
export const FAR_OFFSET = TANGRAM_LUT_WIDTH;
export const STRIPS_OFFSET = FAR_OFFSET + FAR_LUT_WIDTH;
export const STAR_OFFSET = STRIPS_OFFSET + STRIPS_LUT_WIDTH;
export const CERT_SIZE = ATLAS_SIZE / ATLAS_CERT_BLOCK;
export const CERT_TILE_SIZE = TILE_SIZE / ATLAS_CERT_BLOCK;
export const STAR_AXES = Array.from({ length: STAR_RAYS }, (_, i): CutoutPoint => {
  const angle = 2 * Math.PI * i / STAR_RAYS;
  return [Math.cos(angle), Math.sin(angle)];
});

export function quad(y0: number, y1: number, l0: number, r0: number, l1: number, r1: number): CutoutPolygon {
  return [[l0, y0], [r0, y0], [r1, y1], [l1, y1]];
}

export const CARD_SHAPE = [quad(0, 1, 0, 1, 0, 1)];
export const FALLBACK_SHAPES: CutoutShapes = {
  tangram: CARD_SHAPE, far1: CARD_SHAPE, strips: CARD_SHAPE, star: CARD_SHAPE, card: CARD_SHAPE,
};

export function exceedsCertifiedCardGuard(guard: number) {
  return guard > MAX_CERTIFIED_CARD_GUARD;
}

export function msaaSampleGuard(samples: number, width: number, height: number, projection: readonly number[]) {
  const radius = samples === 4 ? 0.405 : samples > 1 ? 0.71 : 0;
  return Math.fround(radius / Math.min(width * projection[0], height * projection[5]));
}

export function perspectiveCardGuard(sampleGuard: number, extent: number, depth: number,
  dx: number, dy: number, dz: number, viewMatrix: readonly number[]) {
  if (!sampleGuard) return 0;
  // The upright card basis is invariant under the tree's yaw, so use world-space vectors.
  const horizontalSquared = dx * dx + dz * dz;
  const y = Math.max(0, dy);
  const distanceSquared = horizontalSquared + y * y;
  const backX = viewMatrix[2], backY = viewMatrix[6], backZ = viewMatrix[10];
  const distance = Math.sqrt(distanceSquared);
  let backRight = backX, backUp = backY;
  if (horizontalSquared >= 1e-8 * distanceSquared && distance > 0) {
    const horizontal = Math.sqrt(horizontalSquared);
    backRight = (backX * dz - backZ * dx) / horizontal;
    backUp = (backY * horizontal - y * (backX * dx + backZ * dz) / horizontal) / distance;
  } else if (distance > 0) {
    backUp = (backY * dz - backZ * y) / distance;
  }
  const farW = depth + extent * (Math.abs(backRight) + Math.abs(backUp));
  const planeTilt = 1 + extent * extent / Math.max(distanceSquared, 1e-8);
  return Math.fround(sampleGuard * farW / extent * planeTilt);
}

export function stripHeight(hemiBasis: boolean) {
  return hemiBasis ? [TANGRAM_BAND_MIN, TANGRAM_BAND_MAX] : [0, 1];
}

const band = (code: number) => TANGRAM_BAND_MIN + code * BAND_SCALE;

function miterTriangle(triangle: CutoutTriangle, pad: number): CutoutPolygon {
  return triangle.map(([x, y], i): CutoutPoint => {
    const prev = triangle[(i + 2) % 3], next = triangle[(i + 1) % 3];
    const ax = x - prev[0], ay = y - prev[1];
    const bx = next[0] - x, by = next[1] - y;
    const aLength = Math.hypot(ax, ay), bLength = Math.hypot(bx, by);
    const aX = ax / aLength, aY = ay / aLength;
    const bX = bx / bLength, bY = by / bLength;
    const denominator = 1 + (aX * bX + aY * bY);
    return [x + pad * (aY + bY) / denominator, y - pad * (aX + bX) / denominator];
  });
}

function decodeTangramBand(bytes: Uint8Array, i: number, pad: number, guard: number): CutoutPolygon | undefined {
  const y0Code = bytes[i], y1Code = bytes[i + 1];
  const first = 4 * (i + 1);
  const l0Code = bytes[first], r0Code = bytes[first + 1], l1Code = bytes[first + 2], r1Code = bytes[first + 3];
  if (y1Code <= y0Code || (l0Code === r0Code && l1Code === r1Code)) return;
  const y0 = band(y0Code), y1 = band(y1Code);
  const l0 = band(l0Code), r0 = band(r0Code), l1 = band(l1Code), r1 = band(r1Code);
  if (l0Code === r0Code) return miterTriangle([[l0, y0], [r1, y1], [l1, y1]], pad);
  if (l1Code === r1Code) return miterTriangle([[l0, y0], [r0, y0], [l1, y1]], pad);

  const h = y1 - y0;
  const sl = (l1 - l0) / h, sr = (r1 - r0) / h;
  const leftGuard = guard * Math.hypot(1, sl), rightGuard = guard * Math.hypot(1, sr);
  const a = l0 - sl * pad - leftGuard, b = r0 - sr * pad + rightGuard;
  const c = l1 + sl * pad - leftGuard, d = r1 + sr * pad + rightGuard;
  return quad(y0 - pad, y1 + pad,
    Math.min(a, (a + b) / 2), Math.max(b, (a + b) / 2),
    Math.min(c, (c + d) / 2), Math.max(d, (c + d) / 2));
}

export function decodeTangramPolygons(bytes: Uint8Array, guard = 0): CutoutPolygon[] {
  if (exceedsCertifiedCardGuard(guard)) return CARD_SHAPE;
  const polygons: CutoutPolygon[] = [];
  const pad = Math.max(CUTOUT_SEAM_PAD, guard);
  for (let i = 0; i < 3; i++) {
    const polygon = decodeTangramBand(bytes, i, pad, guard);
    if (polygon) polygons.push(polygon);
  }
  return polygons;
}

export function decodeTangramTriangles(bytes: Uint8Array, guard = 0): CutoutTriangle[] {
  if (exceedsCertifiedCardGuard(guard)) {
    const [a, b, c, d] = CARD_SHAPE[0];
    return [[a, b, c], [a, c, d]];
  }
  const triangles: CutoutTriangle[] = [];
  const pad = Math.max(CUTOUT_SEAM_PAD, guard);
  for (let i = 0; i < 3; i++) {
    const polygon = decodeTangramBand(bytes, i, pad, guard);
    if (!polygon) continue;
    const [p0, p1, p2, p3] = polygon;
    const first = 4 * (i + 1);
    if (!p3) triangles.push([p0, p1, p2]);
    else if (bytes[first + 2] + bytes[first + 3] > bytes[first] + bytes[first + 1]) {
      triangles.push([p1, p2, p3], [p1, p3, p0]);
    } else triangles.push([p0, p1, p2], [p0, p2, p3]);
  }
  return triangles;
}

export function decodeShapes(bytes: Uint8Array, hemiBasis: boolean): CutoutShapes {
  const far = (i: number) => TANGRAM_FAR_MIN + bytes[4 * FAR_OFFSET + i] * FAR_SCALE;
  const tangram = decodeTangramPolygons(bytes);
  const strips: CutoutPolygon[] = [];
  const [low, high] = stripHeight(hemiBasis);
  const step = (high - low) / STRIPS_ROWS;
  for (let i = 0; i < STRIPS_ROWS; i++) {
    const l = band(bytes[4 * STRIPS_OFFSET + 2 * i]), r = band(bytes[4 * STRIPS_OFFSET + 2 * i + 1]);
    if (r > l) strips.push(quad(low + i * step - CUTOUT_SEAM_PAD, low + (i + 1) * step + CUTOUT_SEAM_PAD, l, r, l, r));
  }
  const center: CutoutPoint = [bytes[4 * STAR_OFFSET + 16] / 255, bytes[4 * STAR_OFFSET + 17] / 255];
  const rim = STAR_AXES.map(([x, y], i): CutoutPoint => {
    const radius = bytes[4 * STAR_OFFSET + i] * STAR_RADIUS_UV / 255;
    return [center[0] + x * radius, center[1] + y * radius];
  });
  return {
    tangram, strips, far1: [[[far(0), far(1)], [far(2), far(3)], [far(4), far(5)]]],
    star: rim.map((p, i) => [center, p, rim[(i + 1) % STAR_RAYS]]), card: CARD_SHAPE,
  };
}

export function polygonArea(poly: CutoutPolygon) {
  let twice = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    twice += a[0] * b[1] - a[1] * b[0];
  }
  return Math.abs(twice) / 2;
}

// Each block holds a 16-bit alpha mask followed by minimum and maximum depth bytes.
export function validateAtlasCertificate(alpha: Uint8Array, depth: Uint8Array, certificate: Uint8Array) {
  if (certificate.length !== CERT_SIZE ** 2 * 4) throw Error('Invalid atlas certificate size.');
  const valid = new Uint8Array((ATLAS_SIZE / TILE_SIZE) ** 2).fill(1);
  const tiles = ATLAS_SIZE / TILE_SIZE;
  for (let by = 0, entry = 0; by < CERT_SIZE; by++) {
    for (let bx = 0; bx < CERT_SIZE; bx++, entry += 4) {
      const tile = Math.floor(by / CERT_TILE_SIZE) * tiles + Math.floor(bx / CERT_TILE_SIZE);
      if (!valid[tile]) continue;
      const mask = certificate[entry] | (certificate[entry + 1] << 8);
      const lo = certificate[entry + 2], hi = certificate[entry + 3];
      for (let y = 0; y < ATLAS_CERT_BLOCK && valid[tile]; y++) {
        let pixel = ((by * ATLAS_CERT_BLOCK + y) * ATLAS_SIZE + bx * ATLAS_CERT_BLOCK) * 4 + 3;
        for (let x = 0; x < ATLAS_CERT_BLOCK; x++, pixel += 4) {
          if ((alpha[pixel] && !(mask & (1 << (y * ATLAS_CERT_BLOCK + x))))
            || depth[pixel] < lo || depth[pixel] > hi) {
            valid[tile] = 0;
            break;
          }
        }
      }
    }
  }
  return valid;
}
