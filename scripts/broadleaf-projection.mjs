import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { decodeTangramRow, decodeGuardedTriangle } from '../src/core/cutout-layout';
import { hemiOctaBasis, isHemiBasisTangramRow, uprightCardBasis } from '../src/core/octahedral';
import { TILE_GUTTER, TILE_SIZE } from '../src/core/types';
import { triangleUnionArea } from '../src/engine/diagnostics';

// Integrate the guarded union inside the exact screen rectangle used by the recorded Radeon pass.
function clippedArea(triangles, rect) {
  const clipped = [];
  for (let poly of triangles) {
    for (const [axis, bound, sign] of [[0, rect[0], 1], [1, rect[1], 1], [0, rect[2], -1], [1, rect[3], -1]]) {
      const points = [];
      for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length];
        const from = (a[axis] - bound) * sign, to = (b[axis] - bound) * sign;
        if (from >= 0) points.push(a);
        if (from * to < 0) {
          const t = from / (from - to);
          points.push(a.map((x, j) => x + (b[j] - x) * t));
        }
      }
      poly = points;
    }
    for (let i = 1; i + 1 < poly.length; i++) clipped.push([poly[0], poly[i], poly[i + 1]]);
  }
  return triangleUnionArea(clipped);
}

function projected(row, view, nearSplitR, width) {
  assert(row.valid);
  const direction = new Vector3(...view.dir), upright = uprightCardBasis(direction);
  const basis = isHemiBasisTangramRow(view.rowIndex, nearSplitR) ? hemiOctaBasis(direction) : upright;
  const radiusInCard = (1 - 2 * TILE_GUTTER / TILE_SIZE) / 1.03;
  const span = width * view.inverse / (Math.tan(18 * Math.PI / 180) * radiusInCard);
  const bin = Math.max(1, Math.ceil(1024 * (0.405 / span * (1 + 2 ** -20) + 2 ** -20)));
  return row.triangles.map((_, i) => decodeGuardedTriangle(row, i, bin).map(([u, v]) =>
    [upright.right, upright.up].map(axis => width / 2 + span * ((u - 0.5) * axis.dot(basis.right) + (v - 0.5) * axis.dot(basis.up)))));
}

export function projectPilot(reference, previous, bytes, views, marked, nearSplitR) {
  const width = reference.marked.pose.width, screen = [0, 0, width, width];
  const oldBytes = Buffer.from(previous.tangramV3Base64, 'base64');
  const areaPair = (view, recorded) => [
    projected(decodeTangramRow(oldBytes, recorded.row), { ...view, rowIndex: recorded.row }, undefined, width),
    projected(decodeTangramRow(bytes, view.rowIndex), view, nearSplitR, width)
  ];
  let empty = 0, maxCalibrationError = 0;
  for (const [i, view] of views.entries()) {
    const saved = reference.views.candidate[i];
    const [old, next] = areaPair(view, saved).map(tris => 4 * clippedArea(tris, screen));
    maxCalibrationError = Math.max(maxCalibrationError, Math.abs(old - saved.unionSamples));
    empty += saved.emptySamples + next - old;
  }
  // Raster snapping changes a few boundary samples; larger errors indicate a wrong camera or basis.
  assert(maxCalibrationError < 150, 'Recorded viewport calibration error: ' + maxCalibrationError);
  const pair = areaPair(marked, reference.marked.candidate);
  const regions = reference.marked.pose.regions.map(({ left, bottom, right, top }, i) => {
    const rect = [left, bottom, right, top].map(x => Math.floor(x * width));
    const [old, next] = pair.map(tris => 4 * clippedArea(tris, rect));
    const projectedEmpty = reference.marked.candidate.regions[i].emptySamples + next - old;
    return 100 * (1 - projectedEmpty / reference.marked.baseline.regions[i].emptySamples);
  });
  return { emptyReductionPct: 100 * (1 - empty / reference.before.emptySamples),
    trunkReductionPct: regions[0], lowerCrownReductionPct: regions[1], maxCalibrationError };
}
