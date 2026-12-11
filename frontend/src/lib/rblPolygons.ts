import type {AutomaticOverlaySurface, OverlayResponse, ProjectedSurface} from './rblScenarios';
import {projectedRbl} from './rblScenarioModel.ts';

export type Point = [number, number];
export const POLYGON_STYLE = {version: 'full-gap-contour-sweep-v4', opacity: 0.28} as const;
export const UNTREATED_TIMELINE_MONTHS = [12, 24, 36, 60] as const;
/** Optional severity demonstration; these targets have no associated years. */
export const ADVANCED_RBL_TARGETS = [40, 60, 80, 95] as const;
export const TREATED_TIMELINE_MONTHS = [12, 24, 36, 60] as const;
export const RECOVERY_LEVELS = [25, 50, 75, 100] as const;
// Illustrative average, not a patient measurement or a validated recovery model.
// Lang & Bartold (2018), Periodontal health: mean ~2 mm, physiological 1–3 mm.
export const HEALTHY_BONE_TARGET = {cej_offset_mm: 2, expert_review_required: true,
  source_url: 'https://aap.onlinelibrary.wiley.com/doi/10.1002/JPER.16-0517'} as const;
const rounded = (n: number) => Number(n.toFixed(2));

/** Interpolate a server-validated baseline using its actual configured rates.
 * No network request, visibility multiplier or time-dependent raster operation.
 */
export function scenarioAtMonth(anchor: OverlayResponse, baselines: AutomaticOverlaySurface[], months: number): OverlayResponse {
  if (!Number.isInteger(months) || months < 0 || months > 60) throw new Error('Follow-up must be between 0 and 60 months.');
  const rates = anchor.parameters;
  if (!rates || ![rates.treated_annual_mm, rates.untreated_annual_mm].every(v => Number.isFinite(v) && v >= 0)) throw new Error('Validated progression parameters are unavailable.');
  const surfaces = anchor.surfaces.map(s => {
    if (s.status !== 'projected') return s;
    const raw = baselines.find(b => b.tooth_id === s.tooth_id && b.surface_id === s.surface_id)?.rbl_percent;
    const measured = projectedRbl(s.original);
    if (raw === null || raw === undefined || !Number.isFinite(raw) || raw < 0 || raw > 100 || measured === null || Math.abs(raw - measured) > .05 || !Number.isFinite(s.root_length.value_mm) || !(s.root_length.value_mm > 0)) {
      return {tooth_id: s.tooth_id, surface_id: s.surface_id, status: 'withheld' as const, reason: 'baseline_landmark_mismatch'};
    }
    const root = s.original.apex.map((a, i) => a - s.original.cej[i]);
    const rootMm = s.root_length.value_mm, marks = s.original;
    function projection(rate: number, previous: ProjectedSurface['treated']): ProjectedSurface['treated'] {
      const requested = rate * (months / 12) / rootMm;
      const remaining = Math.max(0, Math.min(1 - measured! / 100, 1 - raw! / 100));
      const change = Math.min(requested, remaining);
      return {...previous, crest: marks.crest.map((b, i) => b + change * root[i]) as Point,
        displacement_pixels: change * Math.hypot(...root), axial_root_fraction: Math.min(1, measured! / 100 + change),
        apex_level_clamped: requested > remaining, rbl_percent: rounded(Math.min(100, raw! + requested * 100))};
    }
    return {...s, treated: projection(rates.treated_annual_mm, s.treated), untreated: projection(rates.untreated_annual_mm, s.untreated)};
  });
  const projected_count = surfaces.filter(s => s.status === 'projected').length;
  return {...anchor, follow_up_months: months, surfaces, projected_count, withheld_count: surfaces.length - projected_count};
}

/** Existing Mask R-CNN PNG alpha channels identify teeth. Return a separate
 * binary bone-visibility mask; never read or modify radiograph pixels.
 */
export function boneVisibility(width: number, height: number, masks: Uint8ClampedArray[]) {
  const size = width * height;
  if (!Number.isSafeInteger(size) || size <= 0 || size > 40_000_000 || !masks.length) throw new Error('Complete tooth masks are required.');
  const teeth = new Uint8Array(size);
  for (const mask of masks) {
    if (mask.length !== size * 4) throw new Error('Tooth mask dimensions do not match the image.');
    let count = 0;
    for (let i = 0; i < size; i++) if (mask[i * 4 + 3] >= 128) {teeth[i] = 1; count++;}
    if (!count || count === size) throw new Error('Tooth mask is empty or covers the entire image.');
  }
  const visible = new Uint8ClampedArray(size * 4).fill(255);
  // One-pixel guard also protects segmentation borders from SVG interpolation.
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (teeth[y * width + x]) {
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < width && yy < height) visible[(yy * width + xx) * 4 + 3] = 0;
    }
  }
  return visible;
}
