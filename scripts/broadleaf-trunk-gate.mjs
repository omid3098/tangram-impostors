export const trunkMinimumPct = 15;

export function broadleafTrunkException(reductionPct, allowed) {
  if (allowed && reductionPct >= 14.5 && reductionPct < trunkMinimumPct) {
    return { species: 'broadleaf', gate: 'trunk', reductionPct, minimumPct: trunkMinimumPct };
  }
}
