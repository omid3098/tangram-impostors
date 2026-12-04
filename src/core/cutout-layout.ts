import {
  ATLAS_CERT_BLOCK, ATLAS_SIZE, CUTOUT_SEAM_PAD, FAR_LUT_WIDTH, STAR_RADIUS_UV, STAR_RAYS,
  STRIPS_LUT_WIDTH, STRIPS_ROWS, TANGRAM_BAND_MAX, TANGRAM_BAND_MIN, TANGRAM_FAR_MAX,
  TANGRAM_FAR_MIN, TANGRAM_LUT_WIDTH, TILE_SIZE, type CutoutPoint, type CutoutPolygon, type CutoutShapes,
} from './types';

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

export function stripHeight(pole: boolean) {
  return pole ? [TANGRAM_BAND_MIN, TANGRAM_BAND_MAX] : [0, 1];
}

export function decodeShapes(bytes: Uint8Array, pole: boolean): CutoutShapes {
  const band = (i: number) => TANGRAM_BAND_MIN + bytes[i] * BAND_SCALE;
  const far = (i: number) => TANGRAM_FAR_MIN + bytes[4 * FAR_OFFSET + i] * FAR_SCALE;
  const tangram: CutoutPolygon[] = [];
  for (let i = 0; i < 3; i++) {
    const height = band(i + 1) - band(i);
    const first = 4 * (i + 1);
    const l0 = band(first), r0 = band(first + 1), l1 = band(first + 2), r1 = band(first + 3);
    if (height <= 0 || (r0 === l0 && r1 === l1)) continue;
    const t = CUTOUT_SEAM_PAD / height;
    const a = l0 + (l0 - l1) * t, b = r0 + (r0 - r1) * t;
    const c = l1 + (l1 - l0) * t, d = r1 + (r1 - r0) * t;
    tangram.push(quad(band(i) - CUTOUT_SEAM_PAD, band(i + 1) + CUTOUT_SEAM_PAD,
      Math.min(a, (a + b) / 2), Math.max(b, (a + b) / 2),
      Math.min(c, (c + d) / 2), Math.max(d, (c + d) / 2)));
  }
  const strips: CutoutPolygon[] = [];
  const [low, high] = stripHeight(pole);
  const step = (high - low) / STRIPS_ROWS;
  for (let i = 0; i < STRIPS_ROWS; i++) {
    const l = band(4 * STRIPS_OFFSET + 2 * i), r = band(4 * STRIPS_OFFSET + 2 * i + 1);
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
