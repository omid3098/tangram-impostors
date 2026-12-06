import * as THREE from 'three';
import { ATLAS_CELLS, ATLAS_GRID, ATLAS_SIZE, TILE_GUTTER, TILE_SIZE } from './types';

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

const queue = new Int32Array(TILE_SIZE ** 2);

export function bleedAtlasEdges(albedo: Uint8Array, normalDepth: Uint8Array) {
  const colors = new Uint32Array(albedo.buffer, albedo.byteOffset, albedo.length / 4);
  const normals = new Uint32Array(normalDepth.buffer, normalDepth.byteOffset, normalDepth.length / 4);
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

const zbuf = new Float32Array(TILE_SIZE * TILE_SIZE);
const byte = (value: number) => Math.min(255, Math.max(0, Math.round(value)));
const normalByte = (value: number) => byte((0.5 + 0.5 * value) * 255);

export function rasterizeAtlas(
  geometry: THREE.BufferGeometry,
  cardHalfExtent: number,
  albedoBytes: Uint8Array,
  normalDepthBytes: Uint8Array,
): void {
  albedoBytes.fill(0);
  for (let i = 0; i < normalDepthBytes.length; i += 4) {
    normalDepthBytes[i] = 128;
    normalDepthBytes[i + 1] = 128;
    normalDepthBytes[i + 2] = 255;
    normalDepthBytes[i + 3] = 128;
  }
  const position = geometry.getAttribute('position');
  const color = geometry.getAttribute('color');
  const normal = geometry.getAttribute('normal');
  const index = geometry.getIndex();
  const vertexCount = index?.count ?? position.count;
  const invHalf = 1 / cardHalfExtent;
  const halfT = TILE_SIZE * 0.5;
  const minC = TILE_GUTTER, maxC = TILE_SIZE - TILE_GUTTER - 1;
  const n0 = new THREE.Vector3(), n1 = new THREE.Vector3(), n2 = new THREE.Vector3();
  const n = new THREE.Vector3();

  for (let gy = 0; gy < ATLAS_GRID; gy++) {
    for (let gx = 0; gx < ATLAS_GRID; gx++) {
      zbuf.fill(-Infinity);
      const { forward, right, up } = hemiOctaBasis(octUVToDir(gx / ATLAS_CELLS, gy / ATLAS_CELLS));
      const { x: fx, y: fy, z: fz } = forward;
      const { x: rx, y: ry, z: rz } = right;
      const { x: ux, y: uy, z: uz } = up;
      const tx0 = gx * TILE_SIZE, ty0 = gy * TILE_SIZE;

      for (let t = 0; t + 2 < vertexCount; t += 3) {
        const a = index ? index.getX(t) : t;
        const b = index ? index.getX(t + 1) : t + 1;
        const c = index ? index.getX(t + 2) : t + 2;
        const ax = position.getX(a), ay = position.getY(a), az = position.getZ(a);
        const bx = position.getX(b), by = position.getY(b), bz = position.getZ(b);
        const cx = position.getX(c), cy = position.getY(c), cz = position.getZ(c);
        const sx0 = ((ax * rx + ay * ry + az * rz) * invHalf + 1) * halfT;
        const sy0 = ((ax * ux + ay * uy + az * uz) * invHalf + 1) * halfT;
        const sz0 = (ax * fx + ay * fy + az * fz) * invHalf;
        const sx1 = ((bx * rx + by * ry + bz * rz) * invHalf + 1) * halfT;
        const sy1 = ((bx * ux + by * uy + bz * uz) * invHalf + 1) * halfT;
        const sz1 = (bx * fx + by * fy + bz * fz) * invHalf;
        const sx2 = ((cx * rx + cy * ry + cz * rz) * invHalf + 1) * halfT;
        const sy2 = ((cx * ux + cy * uy + cz * uz) * invHalf + 1) * halfT;
        const sz2 = (cx * fx + cy * fy + cz * fz) * invHalf;

        const x0 = Math.max(minC, Math.floor(Math.min(sx0, sx1, sx2)));
        const x1 = Math.min(maxC, Math.floor(Math.max(sx0, sx1, sx2)));
        const y0 = Math.max(minC, Math.floor(Math.min(sy0, sy1, sy2)));
        const y1 = Math.min(maxC, Math.floor(Math.max(sy0, sy1, sy2)));
        if (x0 > x1 || y0 > y1) continue;
        const dx1 = sx1 - sx0, dy1 = sy1 - sy0;
        const dx2 = sx2 - sx0, dy2 = sy2 - sy0;
        const denom = dx1 * dy2 - dy1 * dx2;
        if (Math.abs(denom) < 1e-10) continue;
        const invD = 1 / denom;

        const r0 = color?.getX(a) ?? 1, g0 = color?.getY(a) ?? 1, b0 = color?.getZ(a) ?? 1;
        const r1 = color?.getX(b) ?? 1, g1 = color?.getY(b) ?? 1, b1 = color?.getZ(b) ?? 1;
        const r2 = color?.getX(c) ?? 1, g2 = color?.getY(c) ?? 1, b2 = color?.getZ(c) ?? 1;
        const flatColor = r0 === r1 && r0 === r2 && g0 === g1 && g0 === g2 && b0 === b1 && b0 === b2;
        const red = byte(r0 * 255), green = byte(g0 * 255), blue = byte(b0 * 255);
        if (normal) {
          n0.fromBufferAttribute(normal, a);
          n1.fromBufferAttribute(normal, b);
          n2.fromBufferAttribute(normal, c);
        } else {
          n0.set(bx - ax, by - ay, bz - az).cross(n.set(cx - ax, cy - ay, cz - az));
          n1.copy(n0);
          n2.copy(n0);
        }
        // Positive projected winding is front-facing in bottom-up atlas coordinates.
        const side = denom >= 0 ? 1 : -1;
        const flatNormal = n0.equals(n1) && n0.equals(n2);
        n.copy(n0).normalize().multiplyScalar(side);
        const nx = normalByte(n.x), ny = normalByte(n.y), nz = normalByte(n.z);

        for (let py = y0; py <= y1; py++) {
          const dy = py + 0.5 - sy0;
          for (let px = x0; px <= x1; px++) {
            const dx = px + 0.5 - sx0;
            const w1 = (dx * dy2 - dy * dx2) * invD;
            const w2 = (dx1 * dy - dy1 * dx) * invD;
            const w0 = 1 - w1 - w2;
            if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
            const z = w0 * sz0 + w1 * sz1 + w2 * sz2;
            const zi = py * TILE_SIZE + px;
            if (z > zbuf[zi]) {
              zbuf[zi] = z;
              const adr = ((ty0 + py) * ATLAS_SIZE + (tx0 + px)) * 4;
              albedoBytes[adr] = flatColor ? red : byte((w0 * r0 + w1 * r1 + w2 * r2) * 255);
              albedoBytes[adr + 1] = flatColor ? green : byte((w0 * g0 + w1 * g1 + w2 * g2) * 255);
              albedoBytes[adr + 2] = flatColor ? blue : byte((w0 * b0 + w1 * b1 + w2 * b2) * 255);
              albedoBytes[adr + 3] = 255;
              if (!flatNormal) {
                n.set(
                  w0 * n0.x + w1 * n1.x + w2 * n2.x,
                  w0 * n0.y + w1 * n1.y + w2 * n2.y,
                  w0 * n0.z + w1 * n1.z + w2 * n2.z,
                ).normalize().multiplyScalar(side);
              }
              normalDepthBytes[adr] = flatNormal ? nx : normalByte(n.x);
              normalDepthBytes[adr + 1] = flatNormal ? ny : normalByte(n.y);
              normalDepthBytes[adr + 2] = flatNormal ? nz : normalByte(n.z);
              normalDepthBytes[adr + 3] = byte((0.5 + 0.5 * z) * 255);
            }
          }
        }
      }
    }
  }
  bleedAtlasEdges(albedoBytes, normalDepthBytes);
}
