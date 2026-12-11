import type {ScenarioCandidate} from './rblScenarioModel';

const API = (import.meta.env?.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8000';

export type ScenarioPoint = {time_months: number; treated_rbl_percent: number; untreated_rbl_percent: number; difference_percentage_points: number};
export type ScenarioConfig = {
  untreated_annual_mm: number; treated_annual_mm: number; assumed_root_length_mm: number;
  source_reference: {url: string; title: string; verification: string; rate_interpretation: string; treated_interpretation: string};
  disclaimer: string;
};
export type RootLength = {value_mm: number; source: 'assumed' | 'calibrated'; reference: string; confirmed: true};
export type ScenarioResponse = {
  status: 'EXPERIMENTAL_SCENARIO'; current_rbl_percent: number;
  follow_up_months: number; treated_rbl_percent: number; untreated_rbl_percent: number;
  difference_percentage_points: number; trajectory: ScenarioPoint[];
  root_length: RootLength; parameters: Pick<ScenarioConfig, 'untreated_annual_mm' | 'treated_annual_mm' | 'assumed_root_length_mm'>; source_reference: ScenarioConfig['source_reference'];
  experimental_only: true; clinical_validation: false; disclaimer: string;
};
export type LocalizedSurface = {
  surface_id: string; landmarks: NonNullable<ScenarioCandidate['landmarks']>;
  rbl_percent: number | null; root_length_pixels: number; confidence: number | null;
  origin?: 'model_proposal' | 'reviewer_created' | 'reviewer_edited';
  review_status?: 'automatic_gates_passed' | 'reviewer_confirmed' | 'unreviewed';
  landmark_reliability?: 'acceptable' | 'uncertain';
};
export type LocalizedMeasurement = {
  image_id: string; status: 'measured' | 'not_assessable'; reason: string | null;
  surfaces: LocalizedSurface[]; model_version: string; root_length_unit: 'pixels';
  crop_box: [number, number, number, number];
  diagnostics?: {channel_maxima: Record<string, number>; decoder: string};
};

export type LocalizedTooth = Omit<LocalizedMeasurement, 'image_id'> & {tooth_id: string; bbox: [number, number, number, number]; detector_confidence?: number; tooth_mask_index?: number};
export type ContourReview = {status: string; proposals: ContourProposal[]; requires_individual_review: boolean;
  reviewer_verification_optional?: boolean; experimental_unverified?: boolean;
  bone_line_model_status: string; reason?: string; limitation: string; rejected_pairs?: {tooth_ids: string[]; reason: string}[]};
export type LocalizedBatch = {
  contour_review?: ContourReview;
  tooth_protection_mask_urls?: string[]; tooth_protection_source?: string;
  image_id: string; model_status: 'available' | 'unavailable'; model_error?: string; device: 'cpu';
  model_version: string; detected_tooth_count: number; processed_crop_count: number;
  measured_tooth_count: number; valid_surface_count: number; rejected_tooth_count?: number; teeth: LocalizedTooth[];
};

export type ContourProposal = {
  contour_id: string; points: [number, number][];
  surface_refs: [{tooth_id: string; surface_id: string}, {tooth_id: string; surface_id: string}];
  mask_indices: [number, number]; source: 'image_guided_proposal';
  review_status: 'needs_review' | 'reviewer_confirmed' | 'rejected'; reviewer_id?: string;
  evidence: {supported_fraction: number; median_directional_gradient: number; median_contrast: number;
    method: string; bone_line_hint_used: boolean; full_gap_span_pixels?: number;
    search_gap_width_range_pixels?: number[]; dense_vertex_count?: number; fixed_width_strip_used?: boolean};
};

export type OverlayImage = {imageId: string; src: string; width: number; height: number};
type CrestProjection = {crest: [number, number]; displacement_pixels: number; axial_root_fraction: number; apex_level_clamped: boolean; rbl_percent: number};
export type ProjectedSurface = {
  tooth_id: string; surface_id: string; status: 'projected';
  original: NonNullable<ScenarioCandidate['landmarks']>; root_length_pixels: number;
  current_rbl_percent: number; treated: CrestProjection; untreated: CrestProjection;
  root_length: {value_mm: number; source: 'assumed' | 'calibrated'; reference: string; confirmed?: boolean | null}; reviewer_id: string | null;
  measurement_review_status: 'automatic_gates_passed' | 'reviewer_confirmed';
  trajectory: ScenarioPoint[];
};

export type AutomaticOverlaySurface = {
  tooth_id: string; surface_id: string; rbl_percent: number | null;
  landmarks: ScenarioCandidate['landmarks'] | null;
  review_status: 'automatic_gates_passed' | 'reviewer_confirmed' | 'unreviewed';
  landmark_reliability: 'acceptable' | 'uncertain' | 'missing'; reviewer_id?: string | null;
};

export function contourInputs(teeth: LocalizedTooth[], surfaces: Array<Pick<AutomaticOverlaySurface, 'tooth_id' | 'surface_id' | 'landmarks'>>, masks: string[]) {
  return {teeth: teeth.map((tooth, index) => ({tooth_id: tooth.tooth_id,
    ...(tooth.tooth_mask_index !== undefined ? {tooth_mask_index: tooth.tooth_mask_index}
      : teeth.length === masks.length ? {tooth_mask_index: index} : {}),
    surfaces: surfaces.filter(s => s.tooth_id === tooth.tooth_id && s.landmarks)
      .map(s => ({surface_id: s.surface_id, landmarks: s.landmarks!}))})), tooth_protection_mask_urls: masks};
}

export async function getContourProposals(image: OverlayImage, inputs: ReturnType<typeof contourInputs>, signal?: AbortSignal) {
  const source = await fetch(image.src, {signal});
  if (!source.ok) throw new Error('The original radiograph could not be loaded for contour tracing.');
  const body = new FormData(); body.append('file', await source.blob(), 'radiograph.png');
  body.append('payload', JSON.stringify(inputs));
  return read<ContourReview>(await fetch(`${API}/analysis/rbl-scenarios/contours?image_id=${encodeURIComponent(image.imageId)}`, {
    method: 'POST', body, signal,
  }));
}

export function contourReason(review?: ContourReview | null): string {
  const reasons: Record<string, string> = {
    complete_tooth_masks_required: 'Complete tooth segmentation masks are unavailable.',
    invalid_tooth_masks: 'Tooth masks could not be decoded at the original image dimensions.',
    tooth_mask_association_unavailable: 'The detected teeth cannot be reliably matched to their segmentation masks.',
    no_complete_neighboring_landmarks: 'At least two neighboring teeth need complete CEJ, crest and apex landmarks. Missing apices cannot be invented.',
    no_reliable_image_supported_boundary: 'No continuous image-supported boundary passed the contour checks.',
    weak_image_edge_evidence: 'The bone boundary is too weak or ambiguous in the image.',
    root_facing_boundaries_unavailable: 'Facing root boundaries could not be resolved from the tooth masks.',
    unresolved_interproximal_association: 'The neighboring crest points do not establish a reliable interproximal gap.',
    incompatible_root_directions: 'The associated root directions are incompatible.',
    no_connected_image_supported_path: 'Tooth pixels or missing edge support interrupt the proposed bone boundary.',
  };
  const details = [...new Set(review?.rejected_pairs?.map(p => reasons[p.reason] ?? p.reason.replace(/_/g, ' ')) ?? [])];
  return [reasons[review?.reason ?? ''] ?? (review?.reason?.replace(/_/g, ' ') || 'No reliable contour proposal is available.'), ...details].join(' ');
}

export async function computeOverlayScenarios(image: OverlayImage, surfaces: AutomaticOverlaySurface[], rootMm: number, months: number, signal?: AbortSignal) {
  return read<OverlayResponse>(await fetch(`${API}/analysis/rbl-scenarios/overlays`, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, signal,
    body: JSON.stringify({image_id: image.imageId, width: image.width, height: image.height, follow_up_months: months,
      surfaces: surfaces.map(surface => ({...surface, root_length: {value_mm: rootMm, source: 'assumed',
        reference: `Explicit illustrative root-length assumption ${rootMm} mm; not measured from pixels`}}))}),
  }));
}
export type OverlayResponse = {
  image_id: string; width: number; height: number; follow_up_months: number;
  coordinate_space: 'original_image_pixels'; treated_stabilization: boolean;
  parameters: {treated_annual_mm: number; untreated_annual_mm: number};
  projected_count: number; withheld_count: number;
  surfaces: Array<ProjectedSurface | {tooth_id: string; surface_id: string; status: 'withheld'; reason: string}>;
  experimental_only: true; clinical_validation: false; image_pixels_modified: false; disclaimer: string;
};

async function read<T>(response: Response): Promise<T> {
  const body = await response.json();
  if (!response.ok) {
    const message = typeof body.detail === 'string' ? body.detail
      : Array.isArray(body.detail) ? body.detail.map((item: {msg?: string}) => item.msg || 'Invalid input').join('; ')
      : `Request failed (${response.status})`;
    throw new Error(message);
  }
  return body as T;
}

export async function getScenarioConfig(signal?: AbortSignal) {
  return read<ScenarioConfig>(await fetch(`${API}/analysis/rbl-scenarios/config`, {signal}));
}

export async function getRblScenarios(baseline: ScenarioCandidate, reviewer: string, root: RootLength, months: number, signal?: AbortSignal) {
  const {landmark_reliability: _reliability, ...existingBaseline} = baseline;
  return read<ScenarioResponse>(await fetch(`${API}/analysis/rbl-scenarios`, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, signal,
    body: JSON.stringify({baseline: {...existingBaseline, reviewer_id: reviewer.trim(), review_status: 'reviewer_confirmed'},
      root_length: root, follow_up_months: months}),
  }));
}

export async function localizedRblStatus(signal?: AbortSignal) {
  return read<{available: boolean}>(await fetch(`${API}/analysis/localized-rbl/status`, {signal}));
}

export async function measureLocalizedRbl(imageId: string, file: File, box: number[], signal?: AbortSignal) {
  const body = new FormData(); body.append('file', file); body.append('crop_box', JSON.stringify(box));
  return read<LocalizedMeasurement>(await fetch(`${API}/analysis/localized-rbl/measure?image_id=${encodeURIComponent(imageId)}`, {
    method: 'POST', body, signal,
  }));
}
