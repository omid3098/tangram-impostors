// Additional depth extrema from the 8x8 Radeon ANGLE D3D11 reference atlas.
// Entries are byte offsets of 4x4 blocks, then padded minimum and maximum depth.
export const referenceDepth: Record<string, [number, number, number][]> = {
  broadleaf: [[45880, 147, 169], [154676, 69, 144], [156724, 69, 144], [475456, 81, 130], [477508, 81, 96], [896672, 126, 138], [898720, 125, 138]],
  conifer: [[71252, 128, 164], [87388, 126, 133], [87392, 126, 133], [109716, 84, 172], [109720, 84, 140], [174036, 104, 134], [296904, 126, 185], [311404, 127, 138], [329300, 138, 161], [335544, 105, 136], [364884, 127, 154], [581488, 136, 152], [588708, 61, 177], [700084, 96, 137], [838468, 119, 150], [852044, 136, 185], [902800, 153, 166], [948300, 135, 154], [950344, 101, 154], [958320, 137, 197], [974988, 74, 154], [989656, 105, 130], [989660, 105, 130], [989664, 105, 130], [991704, 105, 120], [1009548, 108, 140]],
  windswept: [[65140, 50, 130], [567628, 121, 165], [701296, 121, 133], [829784, 153, 185]],
};

import { ATLAS_GRID, ATLAS_SIZE, TILE_SIZE } from '../src/core/types';
import { CERT_SIZE, CERT_TILE_SIZE, FINE_ALPHA_CAPS, type FineAlphaBlock, type FineDepthBlock } from '../src/core/cutout-layout';

export function selectFineBlocks(cpuAlpha: Uint8Array, cpuDepth: Uint8Array, gpuAlpha: Uint8Array, gpuDepth: Uint8Array, coarse: Uint8Array) {
  const fineAlpha: FineAlphaBlock[] = [], fineDepth: FineDepthBlock[] = [];
  let differentAlpha = 0, differentDepth = 0;
  for (let tile = 0; tile < ATLAS_GRID ** 2; tile++) {
    const tx = tile % ATLAS_GRID * TILE_SIZE, ty = (tile >> 3) * TILE_SIZE;
    const left = new Int16Array(TILE_SIZE).fill(TILE_SIZE), right = new Int16Array(TILE_SIZE).fill(-1);
    const bottom = new Int16Array(TILE_SIZE).fill(TILE_SIZE), top = new Int16Array(TILE_SIZE).fill(-1);
    for (let y = 0; y < TILE_SIZE; y++) for (let x = 0; x < TILE_SIZE; x++) {
      const p = 4 * ((ty + y) * ATLAS_SIZE + tx + x) + 3;
      differentAlpha += Number(cpuAlpha[p] !== gpuAlpha[p]);
      differentDepth += Number(cpuDepth[p] !== gpuDepth[p]);
      if (Math.max(cpuAlpha[p], gpuAlpha[p]) < 92) continue;
      left[y] = Math.min(left[y], x); right[y] = Math.max(right[y], x);
      bottom[x] = Math.min(bottom[x], y); top[x] = Math.max(top[x], y);
    }
    const priority = new Uint16Array(CERT_TILE_SIZE ** 2);
    function vote(x: number, y: number) {
      if (x >= 0 && x < TILE_SIZE && y >= 0 && y < TILE_SIZE) priority[(y >> 2) * CERT_TILE_SIZE + (x >> 2)]++;
    }
    for (let i = 0; i < TILE_SIZE; i++) {
      // Bleeding copies the foreground depth into transparent texels. Its outer
      // discontinuity can shift alpha onto a ray several texels beyond the rim.
      for (let d = -3; d <= 9; d++) {
        if (right[i] >= 0) { vote(left[i] - d, i); vote(right[i] + d, i); }
        if (top[i] >= 0) { vote(i, bottom[i] - d); vote(i, top[i] + d); }
      }
    }
    const alphaPool: { score: number; record: FineAlphaBlock }[] = [], depthPool: { score: number; record: FineDepthBlock }[] = [];
    for (let b = 0; b < priority.length; b++) {
      if (!priority[b]) continue;
      const bx = (b % CERT_TILE_SIZE) * 4, by = (b >> 6) * 4;
      const i = 4 * (((ty + by) >> 2) * CERT_SIZE + ((tx + bx) >> 2));
      const mask = coarse[i] | coarse[i + 1] << 8;
      const blockId = tile * priority.length + b;
      const codes = new Uint8Array(16), bounds = new Uint8Array(8), texels = new Uint8Array(32);
      let gain = 0, depthGain = 0, texelGain = 0;
      for (let j = 0; j < 8; j += 2) bounds[j] = 255;
      for (let j = 0; j < 16; j++) {
        const p = 4 * ((ty + by + (j >> 2)) * ATLAS_SIZE + tx + bx + (j & 3)) + 3;
        const alpha = Math.max(cpuAlpha[p], gpuAlpha[p]);
        const code = FINE_ALPHA_CAPS.findIndex(c => c >= alpha);
        codes[j] = code;
        if (mask & (1 << j)) gain += 255 - FINE_ALPHA_CAPS[code];
        const k = 2 * (((j >> 2) & 2) + ((j >> 1) & 1));
        texels[j*2] = Math.max(0, Math.min(cpuDepth[p], gpuDepth[p]) - 1);
        texels[j*2+1] = Math.min(255, Math.max(cpuDepth[p], gpuDepth[p]) + 1);
        bounds[k] = Math.min(bounds[k], texels[j*2]);
        bounds[k + 1] = Math.max(bounds[k + 1], texels[j*2+1]);
        texelGain += coarse[i+3] - coarse[i+2] - (texels[j*2+1] - texels[j*2]);
      }
      for (let j = 0; j < 8; j += 2) depthGain += coarse[i + 3] - coarse[i + 2] - (bounds[j + 1] - bounds[j]);
      if (gain > 0) alphaPool.push({ score: gain * priority[b], record: { blockId, codes } });
      if (texelGain > 0) {
        const perTexel = texelGain / 34 > 4 * depthGain / 10;
        depthPool.push({ score: priority[b] * (perTexel ? texelGain / 34 : 4 * depthGain / 10),
          record: { blockId, mode: perTexel ? 1 : 0, bounds: perTexel ? texels : bounds } });
      }
    }
    // The encoder checks the combined per-species budget before row fitting.
    fineAlpha.push(...alphaPool.sort((a, b) => b.score - a.score).slice(0, 64).map(x => x.record));
    let bytes = 0;
    for (const {record} of depthPool.sort((a,b)=>b.score-a.score)) {
      const cost = record.bounds.length + 3;
      if (bytes+cost > 675) continue;
      bytes += cost;
      fineDepth.push(record);
    }
  }
  return { fineAlpha, fineDepth, differentAlpha, differentDepth };
}
