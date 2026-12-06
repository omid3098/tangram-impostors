import {
  ATLAS_CERT_BLOCK, ATLAS_SIZE, CUTOUT_SEAM_PAD, FAR_LUT_WIDTH, MAX_CERTIFIED_CARD_GUARD, STAR_RADIUS_UV, STAR_RAYS,
  STRIPS_LUT_WIDTH, STRIPS_ROWS, TANGRAM_BAND_MAX, TANGRAM_BAND_MIN, TANGRAM_BYTES_PER_ROW, TANGRAM_COORD_MIN,
  TANGRAM_COORD_STEP, TANGRAM_FAR_MAX, TANGRAM_FAR_MIN, TANGRAM_INVALID_WORD, TANGRAM_TEX_ROWS_PER_SCANLINE,
  TANGRAM_TEX_WIDTH, TANGRAM_TOTAL_ROWS, TILE_SIZE, V2_TANGRAM_LUT_WIDTH,
  type CutoutPoint, type CutoutPolygon, type CutoutShapes, type EffectiveTangramState, type FineAtlasCertificate,
  type TangramFallbackReason, type TangramRow,
} from './types';

export type CutoutTriangle = [CutoutPoint, CutoutPoint, CutoutPoint];

export const BAND_SCALE = (TANGRAM_BAND_MAX - TANGRAM_BAND_MIN) / 255;
export const FAR_SCALE = (TANGRAM_FAR_MAX - TANGRAM_FAR_MIN) / 255;
export const FAR_OFFSET = V2_TANGRAM_LUT_WIDTH;
export const STRIPS_OFFSET = FAR_OFFSET + FAR_LUT_WIDTH;
export const STAR_OFFSET = STRIPS_OFFSET + STRIPS_LUT_WIDTH;
export const LEGACY_FAR_OFFSET = 0;
export const LEGACY_STRIPS_OFFSET = FAR_LUT_WIDTH;
export const LEGACY_STAR_OFFSET = LEGACY_STRIPS_OFFSET + STRIPS_LUT_WIDTH;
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

function miterTriangle(triangle: CutoutTriangle, pad: number, outerEdges = 7): CutoutTriangle {
  const corner = (i: number): CutoutPoint => {
    const [x, y] = triangle[i];
    const prev = triangle[(i + 2) % 3], next = triangle[(i + 1) % 3];
    const ax = x - prev[0], ay = y - prev[1];
    const bx = next[0] - x, by = next[1] - y;
    const aLength = Math.hypot(ax, ay), bLength = Math.hypot(bx, by);
    const aX = ax / aLength, aY = ay / aLength;
    const bX = bx / bLength, bY = by / bLength;
    const seam = Math.min(pad, CUTOUT_SEAM_PAD);
    const incoming = outerEdges & (1 << ((i + 2) % 3)) ? pad : seam;
    const outgoing = outerEdges & (1 << i) ? pad : seam;
    if (incoming !== outgoing) {
      const determinant = aX * bY - aY * bX;
      return [x + (outgoing * aX - incoming * bX) / determinant, y + (outgoing * aY - incoming * bY) / determinant];
    }
    const denominator = 1 + (aX * bX + aY * bY);
    return [x + outgoing * (aY + bY) / denominator, y - outgoing * (aX + bX) / denominator];
  };
  return [corner(0), corner(1), corner(2)];
}

const INVALID_TANGRAM_ROW: TangramRow = {
  valid: false, triCount: 6, vertexCount: 8, vertices: [], boundary: [], triangles: [],
  word: TANGRAM_INVALID_WORD, nominalArea: 0, minAngleDeg: 0,
};

const cross = (a: CutoutPoint, b: CutoutPoint, c: CutoutPoint) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

export function triangleMinAngleDeg([a, b, c]: CutoutTriangle): number {
  const twiceArea = Math.abs(cross(a, b, c));
  const angle = (p: CutoutPoint, q: CutoutPoint, r: CutoutPoint) =>
    Math.atan2(twiceArea, (q[0] - p[0]) * (r[0] - p[0]) + (q[1] - p[1]) * (r[1] - p[1]));
  return Math.min(angle(a, b, c), angle(b, c, a), angle(c, a, b)) * (180 / Math.PI);
}

/** Minimum signed distance from a point to the three support lines of a CCW triangle. */
export function triangleDiskClearance(triangle: CutoutTriangle, center: CutoutPoint, radius: number): number {
  let clearance = Infinity;
  for (let i = 0; i < 3; i++) {
    const a = triangle[i], b = triangle[(i + 1) % 3];
    clearance = Math.min(clearance, cross(a, b, center) / Math.hypot(b[0] - a[0], b[1] - a[1]) - radius);
  }
  return clearance;
}

function onSegment(a: CutoutPoint, b: CutoutPoint, p: CutoutPoint) {
  return (p[0] - a[0]) * (p[0] - b[0]) <= 0 && (p[1] - a[1]) * (p[1] - b[1]) <= 0;
}

function segmentsIntersect(a: CutoutPoint, b: CutoutPoint, c: CutoutPoint, d: CutoutPoint) {
  const abC = cross(a, b, c), abD = cross(a, b, d), cdA = cross(c, d, a), cdB = cross(c, d, b);
  return (abC * abD < 0 && cdA * cdB < 0)
    || (abC === 0 && onSegment(a, b, c)) || (abD === 0 && onSegment(a, b, d))
    || (cdA === 0 && onSegment(c, d, a)) || (cdB === 0 && onSegment(c, d, b));
}

export function validateTangramRowBytes(bytes: Uint8Array, rowIndex: number):
  { valid: boolean; reason?: string; row?: TangramRow } {
  const fail = (reason: string) => ({ valid: false, reason });
  const offset = rowIndex * TANGRAM_BYTES_PER_ROW;
  if (!Number.isSafeInteger(rowIndex) || rowIndex < 0 || offset + TANGRAM_BYTES_PER_ROW > bytes.length) {
    return fail('Row outside Tangram payload.');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset + offset, TANGRAM_BYTES_PER_ROW);
  const word = view.getUint32(16, true);
  if (word === TANGRAM_INVALID_WORD) return fail('Invalid Tangram sentinel.');
  const triCount = (3 + (word & 3)) as TangramRow['triCount'];
  const vertexCount = (triCount + 2) as TangramRow['vertexCount'];
  if (triCount < 6 && word >>> (2 + 6 * (triCount - 1))) return fail('Nonzero reserved Tangram bits.');
  const coords: CutoutPoint[] = [];
  for (let i = 0; i < vertexCount; i++) coords.push([view.getUint8(2 * i), view.getUint8(2 * i + 1)]);
  for (let i = 2 * vertexCount; i < 16; i++) {
    if (view.getUint8(i)) return fail('Nonzero unused Tangram vertex.');
  }
  const boundary = [0, 1, 2];
  const triangles: [number, number, number][] = [[0, 1, 2]];
  let twiceArea = cross(coords[0], coords[1], coords[2]);
  if (twiceArea <= 0) return fail('Tangram root must have positive area.');
  for (let t = 1; t < triCount; t++) {
    const p = (word >>> (2 + 6 * (t - 1))) & 63;
    const a = p & 7, b = p >> 3, c = t + 2;
    if (a >= c || b >= c || a === b) return fail('Invalid Tangram ear parent.');
    const edge = boundary.indexOf(a);
    if (boundary[(edge + 1) % boundary.length] !== b) return fail('Tangram ear parent edge is not on the boundary.');
    const area = cross(coords[b], coords[a], coords[c]);
    if (area <= 0) return fail('Tangram ear must have positive area.');
    twiceArea += area;
    boundary.splice(edge + 1, 0, c);
    triangles.push([b, a, c]);
  }
  // The directed edge sum cancels internal edges. On a simple CCW boundary, the positive
  // triangles have winding sum 1 inside and 0 outside, so they tile it without overlap.
  let boundaryArea = 0;
  for (let i = 0; i < vertexCount; i++) {
    const prev = coords[boundary[(i + vertexCount - 1) % vertexCount]];
    const a = coords[boundary[i]], b = coords[boundary[(i + 1) % vertexCount]];
    if (cross(prev, a, b) === 0 && (onSegment(prev, a, b) || onSegment(a, b, prev))) {
      return fail('Tangram boundary doubles back.');
    }
    for (let j = i + 2; j < vertexCount; j++) {
      if (i === 0 && j === vertexCount - 1) continue;
      if (segmentsIntersect(a, b, coords[boundary[j]], coords[boundary[(j + 1) % vertexCount]])) {
        return fail('Tangram boundary intersects itself.');
      }
    }
    boundaryArea += a[0] * b[1] - a[1] * b[0];
  }
  if (boundaryArea !== twiceArea) return fail('Tangram triangles do not tile the boundary.');
  const vertices = coords.map(([x, y]): CutoutPoint => [TANGRAM_COORD_MIN + x / 170, TANGRAM_COORD_MIN + y / 170]);
  const minAngleDeg = Math.min(...triangles.map(([a, b, c]) => triangleMinAngleDeg([coords[a], coords[b], coords[c]])));
  return {
    valid: true,
    row: { valid: true, triCount, vertexCount, vertices, boundary, triangles, word,
      nominalArea: twiceArea * TANGRAM_COORD_STEP ** 2 / 2, minAngleDeg },
  };
}

export function decodeTangramRow(bytes: Uint8Array, rowIndex: number): TangramRow {
  return validateTangramRowBytes(bytes, rowIndex).row ?? INVALID_TANGRAM_ROW;
}

export function encodeTangramRow(vertices: readonly [number, number][], triangles: readonly [number, number, number][],
  out = new Uint8Array(TANGRAM_BYTES_PER_ROW), byteOffset = 0): Uint8Array {
  const triCount = triangles.length;
  if (triCount < 3 || triCount > 6 || vertices.length !== triCount + 2) throw Error('Invalid Tangram dimensions.');
  if (!Number.isSafeInteger(byteOffset) || byteOffset < 0 || byteOffset + TANGRAM_BYTES_PER_ROW > out.length) {
    throw RangeError('Tangram row exceeds output buffer.');
  }
  const maxCoord = TANGRAM_COORD_MIN + 255 * TANGRAM_COORD_STEP;
  const coords = vertices.map(([x, y]) => [x, y].map(value => {
    if (!Number.isFinite(value) || value < TANGRAM_COORD_MIN || value > maxCoord) throw Error('Tangram vertex out of range.');
    return Math.round((value - TANGRAM_COORD_MIN) / TANGRAM_COORD_STEP);
  }));
  const remaining = [...triangles];
  const uses = new Uint8Array(vertices.length);
  for (const [a, b, c] of remaining) {
    if (!vertices[a] || !vertices[b] || !vertices[c] || cross(vertices[a], vertices[b], vertices[c]) <= 0) {
      throw Error('Tangram triangle must use valid vertices and have positive area.');
    }
    uses[a]++;
    uses[b]++;
    uses[c]++;
  }
  const ears: [number, number, number][] = [];
  while (remaining.length > 1) {
    const ear = remaining.findIndex(triangle => triangle.some(i => uses[i] === 1));
    if (ear < 0) throw Error('Cannot remove a Tangram ear.');
    const [triangle] = remaining.splice(ear, 1);
    const tip = triangle.findIndex(i => uses[i] === 1);
    ears.push([triangle[(tip + 1) % 3], triangle[(tip + 2) % 3], triangle[tip]]);
    for (const i of triangle) uses[i]--;
  }
  const order = [...remaining[0]];
  let word = triCount - 3;
  for (const [b, a, tip] of ears.reverse()) {
    const parentA = order.indexOf(a), parentB = order.indexOf(b);
    if (parentA < 0 || parentB < 0 || order.includes(tip)) throw Error('Tangram ears do not connect to the root.');
    word |= (parentA | (parentB << 3)) << (2 + 6 * (order.length - 3));
    order.push(tip);
  }
  const bytes = new Uint8Array(TANGRAM_BYTES_PER_ROW);
  for (let i = 0; i < order.length; i++) bytes.set(coords[order[i]], 2 * i);
  new DataView(bytes.buffer).setUint32(16, word, true);
  const result = validateTangramRowBytes(bytes, 0);
  if (!result.valid) throw Error(result.reason);
  out.set(bytes, byteOffset);
  return out;
}

export function effectiveTangram(row: TangramRow, rowIndex: number, opts: {
  blend: boolean; parallax: boolean; cardGuard: number; validAsset: boolean; inDomain: boolean; rowCount?: number; isShadow?: boolean;
}): EffectiveTangramState {
  const { blend, parallax, cardGuard, validAsset, inDomain, isShadow } = opts;
  let reason: TangramFallbackReason = 'none';
  if (!blend || !parallax) reason = 'mode';
  else if (isShadow) reason = 'invalid';
  else if (!validAsset) reason = 'invalid';
  else if (!inDomain || !Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= (opts.rowCount ?? TANGRAM_TOTAL_ROWS)) reason = 'guard';
  else if (!row.valid) reason = 'invalid';
  else if (!Number.isFinite(cardGuard) || exceedsCertifiedCardGuard(cardGuard)) reason = 'guard';
  const useCardFallback = reason !== 'none';
  return { useCardFallback, reason, activeTriangles: useCardFallback ? 2 : row.triCount, rowIndex, cardGuard };
}

/** Round the UV pad upward. The renderer passes max(cardGuard, CUTOUT_SEAM_PAD). */
export function guardToBin(g: number): number {
  return Math.min(1024 * MAX_CERTIFIED_CARD_GUARD, Math.max(0, Math.ceil(1024 * g) || 0));
}

const tangramEdgeMasks = new WeakMap<TangramRow, Uint8Array>();

export function tangramGuardMasks(row: TangramRow): Uint8Array {
  const cached = tangramEdgeMasks.get(row);
  if (cached) return cached;
  const outer = new Uint8Array(row.triangles.length).fill(7);
  const groups = row.triangles.map((_, i) => 1 << i);
  const points: CutoutPoint[] = row.vertices.map(([x, y]) =>
    [Math.round((x - TANGRAM_COORD_MIN) / TANGRAM_COORD_STEP), Math.round((y - TANGRAM_COORD_MIN) / TANGRAM_COORD_STEP)]);
  const edges = row.triangles.flatMap((triangle, face) => triangle.map((a, corner) =>
    ({ a, b: triangle[(corner + 1) % 3], face, corner, opposite: -1 })));
  const seams = [];
  for (const [i, edge] of edges.entries()) {
    const opposite = edges.findIndex(({ a, b }) => a === edge.b && b === edge.a);
    edge.opposite = opposite;
    if (opposite > i) {
      const a = points[edge.a], b = points[edge.b];
      seams.push({ edge, lengthSquared: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 });
    }
  }
  seams.sort((a, b) => b.lengthSquared - a.lengthSquared);
  for (const { edge } of seams) {
    const opposite = edges[edge.opposite];
    if (groups[edge.face] === groups[opposite.face]) continue;
    const group = groups[edge.face] | groups[opposite.face];
    const containsFace = (face: number) => (group & (1 << face)) !== 0;
    const convex = edges.every(({ a, b, face, opposite }) =>
      !containsFace(face) || (opposite >= 0 && containsFace(edges[opposite].face))
      || edges.every(vertex => !containsFace(vertex.face) || cross(points[a], points[b], points[vertex.a]) >= 0));
    if (!convex) continue;

    // Every point within the guard satisfies the convex group's shifted outer half-planes.
    // Orient the internal edges toward that point. A sink in the triangulation tree contains it.
    for (let face = 0; face < groups.length; face++) if (containsFace(face)) groups[face] = group;
    outer[edge.face] &= ~(1 << edge.corner);
    outer[opposite.face] &= ~(1 << opposite.corner);
  }
  tangramEdgeMasks.set(row, outer);
  return outer;
}

export function decodeGuardedTriangle(row: TangramRow, triIndex: number, guardBin: number): CutoutTriangle | null {
  const indices = row.valid && row.triangles[triIndex];
  if (!indices) return null;
  const [a, b, c] = indices;
  const triangle: CutoutTriangle = [row.vertices[a], row.vertices[b], row.vertices[c]];
  return miterTriangle(triangle, guardToBin(guardBin / 1024) / 1024, tangramGuardMasks(row)[triIndex]);
}

export function packTangramTexture(bytes?: Uint8Array, rowCount = TANGRAM_TOTAL_ROWS): { data: Uint8Array<ArrayBuffer>; rows: TangramRow[] } {
  const data = new Uint8Array(TANGRAM_TEX_WIDTH * Math.ceil(rowCount / TANGRAM_TEX_ROWS_PER_SCANLINE) * 4).fill(255);
  const rows = new Array<TangramRow>(rowCount).fill(INVALID_TANGRAM_ROW);
  if (bytes?.length === rowCount * TANGRAM_BYTES_PER_ROW) {
    for (let i = 0; i < rows.length; i++) {
      const row = decodeTangramRow(bytes, i);
      if (!row.valid) continue;
      const offset = i * TANGRAM_BYTES_PER_ROW;
      data.set(bytes.subarray(offset, offset + TANGRAM_BYTES_PER_ROW), offset);
      rows[i] = row;
    }
  }
  return { data, rows };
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
  return { ...decodeLegacyShapes(bytes.subarray(4 * FAR_OFFSET), hemiBasis), tangram: decodeTangramPolygons(bytes) };
}

export function decodeLegacyShapes(bytes: Uint8Array, hemiBasis: boolean): CutoutShapes {
  const far = (i: number) => TANGRAM_FAR_MIN + bytes[i] * FAR_SCALE;
  const strips: CutoutPolygon[] = [];
  const [low, high] = stripHeight(hemiBasis);
  const step = (high - low) / STRIPS_ROWS;
  for (let i = 0; i < STRIPS_ROWS; i++) {
    const l = band(bytes[4 * LEGACY_STRIPS_OFFSET + 2 * i]), r = band(bytes[4 * LEGACY_STRIPS_OFFSET + 2 * i + 1]);
    if (r > l) strips.push(quad(low + i * step - CUTOUT_SEAM_PAD, low + (i + 1) * step + CUTOUT_SEAM_PAD, l, r, l, r));
  }
  const center: CutoutPoint = [bytes[4 * LEGACY_STAR_OFFSET + 16] / 255, bytes[4 * LEGACY_STAR_OFFSET + 17] / 255];
  const rim = STAR_AXES.map(([x, y], i): CutoutPoint => {
    const radius = bytes[4 * LEGACY_STAR_OFFSET + i] * STAR_RADIUS_UV / 255;
    return [center[0] + x * radius, center[1] + y * radius];
  });
  return {
    tangram: CARD_SHAPE, strips, far1: [[[far(0), far(1)], [far(2), far(3)], [far(4), far(5)]]],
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
  if (alpha.length !== ATLAS_SIZE ** 2 * 4 || depth.length !== alpha.length) throw Error('Invalid live atlas size.');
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

export const FINE_ALPHA_CAPS = [0, 46, 92, 255] as const;

export interface FineAlphaBlock {
  blockId: number;
  codes: ArrayLike<number>;
}

export interface FineDepthBlock {
  blockId: number;
  mode: 0 | 1;
  bounds: ArrayLike<number>;
}

function fineAtlasDimensions(grid: number, tileSize: number) {
  if (!Number.isSafeInteger(grid) || grid < 1 || !Number.isSafeInteger(tileSize)
    || tileSize < ATLAS_CERT_BLOCK || tileSize % ATLAS_CERT_BLOCK !== 0) throw Error('Invalid fine atlas dimensions.');
  const size = grid * tileSize;
  if (!Number.isSafeInteger(size ** 2 * 4)) throw Error('Fine atlas dimensions exceed supported range.');
  const blocksPerSide = tileSize / ATLAS_CERT_BLOCK;
  return { size, blocksPerSide, blocksPerTile: blocksPerSide ** 2, blockCount: (size / ATLAS_CERT_BLOCK) ** 2 };
}

function depthPayloadLength(mode: number): number {
  if (mode === 0) return 8;
  if (mode === 1) return 32;
  throw Error('Invalid fine atlas depth mode.');
}

function validateDepthBounds(mode: number, bounds: ArrayLike<number>) {
  if (bounds.length !== depthPayloadLength(mode)) throw Error('Invalid fine atlas depth payload size.');
  for (let i = 0; i < bounds.length; i += 2) {
    const lo = bounds[i], hi = bounds[i + 1];
    if (!Number.isInteger(lo) || !Number.isInteger(hi) || lo < 0 || hi > 255 || (lo > hi && (lo !== 255 || hi !== 0))) {
      throw Error('Invalid fine atlas depth interval.');
    }
  }
}

export function encodeFineAtlasCertificate({ grid, tileSize, fineAlpha, fineDepth }: {
  grid: number; tileSize: number; fineAlpha: readonly FineAlphaBlock[]; fineDepth: readonly FineDepthBlock[];
}): FineAtlasCertificate {
  const { blockCount } = fineAtlasDimensions(grid, tileSize);
  function encode<T extends { blockId: number }>(blocks: readonly T[], writePayload: (block: T, bytes: number[]) => void) {
    const bytes: number[] = [];
    let prev = -1;
    for (const block of [...blocks].sort((a, b) => a.blockId - b.blockId)) {
      const { blockId } = block;
      if (!Number.isSafeInteger(blockId) || blockId <= prev || blockId >= blockCount) throw Error('Invalid fine atlas block ID.');
      let delta = blockId - prev;
      while (delta >= 128) {
        bytes.push((delta % 128) + 128);
        delta = Math.floor(delta / 128);
      }
      bytes.push(delta);
      writePayload(block, bytes);
      prev = blockId;
    }
    return btoa(bytes.map(byte => String.fromCharCode(byte)).join(''));
  }
  const fineAlphaBase64 = encode(fineAlpha, ({ codes }, bytes) => {
    if (codes.length !== 16) throw Error('Invalid fine atlas alpha payload size.');
    for (let i = 0; i < 16; i += 4) {
      let packed = 0;
      for (let j = 0; j < 4; j++) {
        const code = codes[i + j];
        if (!Number.isInteger(code) || code < 0 || code > 3) throw Error('Invalid fine atlas alpha code.');
        packed |= code << (2 * j);
      }
      bytes.push(packed);
    }
  });
  const fineDepthBase64 = encode(fineDepth, ({ mode, bounds }, bytes) => {
    validateDepthBounds(mode, bounds);
    bytes.push(mode, ...Array.from(bounds));
  });
  return { version: 1, grid, tileSize, blockSize: ATLAS_CERT_BLOCK, fineAlphaBlockCount: fineAlpha.length,
    fineAlphaBase64, fineDepthBlockCount: fineDepth.length, fineDepthBase64 };
}

export function decodeFineAtlasCertificate(cert: FineAtlasCertificate): {
  fineAlpha: FineAlphaBlock[]; fineDepth: FineDepthBlock[]; byteLength: number;
} {
  if (!cert || cert.version !== 1 || cert.blockSize !== ATLAS_CERT_BLOCK) throw Error('Invalid fine atlas certificate version or block size.');
  const { blockCount } = fineAtlasDimensions(cert.grid, cert.tileSize);
  let byteLength = 0;
  function decode<T>(base64: string, count: number, minBytes: number,
    readPayload: (blockId: number, bytes: Uint8Array, offset: number) => [T, number]): T[] {
    if (typeof base64 !== 'string') throw Error('Invalid fine atlas base64 payload.');
    const bytes = Uint8Array.from(atob(base64), char => char.charCodeAt(0));
    if (!Number.isSafeInteger(count) || count < 0 || count > blockCount || count * minBytes > bytes.length) {
      throw Error('Invalid fine atlas block count.');
    }
    const blocks: T[] = [];
    let offset = 0, blockId = -1;
    for (let i = 0; i < count; i++) {
      let delta = 0, place = 1, digit: number;
      do {
        if (offset >= bytes.length || place > blockCount) throw Error('Invalid fine atlas block delta.');
        digit = bytes[offset++];
        delta += (digit & 127) * place;
        place *= 128;
      } while (digit >= 128);
      if (digit === 0 || delta >= blockCount - blockId) throw Error('Invalid fine atlas block delta.');
      blockId += delta;
      const [block, length] = readPayload(blockId, bytes, offset);
      blocks.push(block);
      offset += length;
    }
    if (offset !== bytes.length) throw Error('Unexpected fine atlas payload length.');
    byteLength += bytes.length;
    return blocks;
  }
  const fineAlpha = decode<FineAlphaBlock>(cert.fineAlphaBase64, cert.fineAlphaBlockCount, 5, (blockId, bytes, offset) => {
    if (offset + 4 > bytes.length) throw Error('Truncated fine atlas alpha payload.');
    const codes = Uint8Array.from({ length: 16 }, (_, i) => (bytes[offset + (i >> 2)] >> (2 * (i & 3))) & 3);
    return [{ blockId, codes }, 4];
  });
  const fineDepth = decode<FineDepthBlock>(cert.fineDepthBase64, cert.fineDepthBlockCount, 10, (blockId, bytes, offset) => {
    const mode = bytes[offset] as FineDepthBlock['mode'];
    const length = depthPayloadLength(mode);
    const bounds = bytes.subarray(offset + 1, offset + 1 + length);
    validateDepthBounds(mode, bounds);
    return [{ blockId, mode, bounds }, 1 + length];
  });
  return { fineAlpha, fineDepth, byteLength };
}

export function validateLiveFineAtlasCertificate(cert: FineAtlasCertificate, rgba: Uint8Array, depthRgba: Uint8Array):
  { valid: boolean; reason?: string; checkedAlphaBlocks: number; checkedDepthBlocks: number } {
  let checkedAlphaBlocks = 0, checkedDepthBlocks = 0;
  const fail = (reason: string) => ({ valid: false, reason, checkedAlphaBlocks, checkedDepthBlocks });
  try {
    const { fineAlpha, fineDepth } = decodeFineAtlasCertificate(cert);
    const { size, blocksPerSide, blocksPerTile } = fineAtlasDimensions(cert.grid, cert.tileSize);
    if (rgba.length !== size ** 2 * 4 || depthRgba.length !== rgba.length) return fail('Invalid live fine atlas size.');
    const pixelAt = (blockId: number, i: number) => {
      const tile = Math.floor(blockId / blocksPerTile), block = blockId % blocksPerTile;
      const x = (tile % cert.grid) * cert.tileSize + (block % blocksPerSide) * 4 + (i & 3);
      const y = Math.floor(tile / cert.grid) * cert.tileSize + Math.floor(block / blocksPerSide) * 4 + (i >> 2);
      return (y * size + x) * 4 + 3;
    };
    for (const { blockId, codes } of fineAlpha) {
      for (let i = 0; i < 16; i++) {
        if (rgba[pixelAt(blockId, i)] > FINE_ALPHA_CAPS[codes[i]]) return fail(`Fine atlas alpha exceeded in block ${blockId}, texel ${i}.`);
      }
      checkedAlphaBlocks++;
    }
    for (const { blockId, mode, bounds } of fineDepth) {
      for (let i = 0; i < 16; i++) {
        const j = 2 * (mode === 0 ? ((i >> 2) & 2) + ((i >> 1) & 1) : i);
        const lo = bounds[j], hi = bounds[j + 1];
        if (lo === 255 && hi === 0) continue;
        const depth = depthRgba[pixelAt(blockId, i)];
        if (depth < lo || depth > hi) return fail(`Fine atlas depth exceeded in block ${blockId}, texel ${i}.`);
      }
      checkedDepthBlocks++;
    }
    return { valid: true, checkedAlphaBlocks, checkedDepthBlocks };
  } catch (error) {
    return fail(error instanceof Error ? error.message : String(error));
  }
}
