import type {UnifiedModelReviewResponse} from '../types';

export type ScenarioCandidate = {
  image_id: string;
  tooth_id: string;
  surface_id: string;
  rbl_percent: number;
  measurement_source: 'perio_kpt_direct_rbl' | 'localized_unet_v2' | 'reviewed_landmarks_projected';
  landmarks?: {cej: [number, number]; crest: [number, number]; apex: [number, number]};
  landmark_reliability?: 'acceptable' | 'uncertain';
};

export function scenarioCandidates(review: UnifiedModelReviewResponse): ScenarioCandidate[] {
  const candidates = review.connected_perio_kpt.instances.flatMap(tooth =>
    (['mesial', 'distal'] as const).flatMap(surface => {
      const value = tooth.direct_rbl?.[surface];
      return value?.status === 'acceptable' && typeof value.rbl_percent === 'number'
        && Number.isFinite(value.rbl_percent) && value.rbl_percent >= 0 && value.rbl_percent <= 100
        ? [{image_id: review.image_id, tooth_id: String(tooth.instance_id), surface_id: surface,
          rbl_percent: value.rbl_percent, measurement_source: 'perio_kpt_direct_rbl' as const,
          ...gatedLandmarks(tooth.landmarks ?? [], surface)}]
        : [];
    }));
  return candidates.sort((a, b) => b.rbl_percent - a.rbl_percent);
}

function gatedLandmarks(points: UnifiedModelReviewResponse['connected_perio_kpt']['instances'][number]['landmarks'], surface: 'mesial' | 'distal') {
  const side = surface === 'mesial' ? 'm' : 'd';
  const names = {cej: `CEJ-${side}`, crest: `BL-${side}`, apex: `RL-${side}`};
  const landmarks: Partial<NonNullable<ScenarioCandidate['landmarks']>> = {};
  for (const key of ['cej', 'crest', 'apex'] as const) {
    const point = points.find(p => p.type === names[key]);
    if (!point || point.confidence_status !== 'acceptable' || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return {};
    landmarks[key] = [point.x!, point.y!];
  }
  return {landmarks: landmarks as NonNullable<ScenarioCandidate['landmarks']>, landmark_reliability: 'acceptable' as const};
}

export function scenarioCandidate(review: UnifiedModelReviewResponse): ScenarioCandidate | null {
  return scenarioCandidates(review)[0] ?? null;
}

export function surfaceKey(candidate: ScenarioCandidate): string {
  return JSON.stringify([candidate.image_id, candidate.tooth_id, candidate.surface_id]);
}

export function overlayEligible(candidate: ScenarioCandidate): boolean {
  if (!candidate.landmarks || candidate.landmark_reliability === 'uncertain') return false;
  if (!Object.values(candidate.landmarks).every(p => p.every(v => v >= 0))) return false;
  const measured = projectedRbl(candidate.landmarks);
  return measured !== null && Math.abs(measured - candidate.rbl_percent) <= .05;
}

export const ASSUMED_ROOT_LENGTH_MM = {minimum: 8, maximum: 25, default: 13} as const;

export function positiveLength(value: string): number | null {
  if (!value.trim()) return null;
  const length = Number(value);
  return Number.isFinite(length) && length >= ASSUMED_ROOT_LENGTH_MM.minimum && length <= ASSUMED_ROOT_LENGTH_MM.maximum ? length : null;
}

export function projectedRbl(points: NonNullable<ScenarioCandidate['landmarks']> | null): number | null {
  if (!points || !(['cej', 'crest', 'apex'] as const).every(mark => Array.isArray(points[mark])
    && points[mark].length === 2 && points[mark].every(Number.isFinite))) return null;
  const root = points.apex.map((v, i) => v - points.cej[i]);
  const offset = points.crest.map((v, i) => v - points.cej[i]);
  const length = Math.hypot(...root);
  if (length < 5) return null;
  const axial = offset.reduce((sum, v, i) => sum + v * root[i], 0) / length;
  const lateral = Math.hypot(...offset.map((v, i) => v - axial * root[i] / length));
  const result = 100 * axial / length;
  return result >= 0 && result <= 100 && lateral / length <= .35 ? result : null;
}
