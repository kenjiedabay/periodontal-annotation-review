// Use the page's origin by default so a single reverse proxy or Cloudflare
// tunnel can carry both the frontend and API. A separately hosted backend can
// still be selected explicitly with VITE_API_URL.
export const VALIDATION_API = ((import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || '') + '/api/expert-validation';
export type Point = [number, number];
export type Landmark = { state: 'visible' | 'not_visible' | 'uncertain' | 'not_applicable'; point: Point | null; reason: string };
export type AnnotationProvenance = 'not_recorded' | 'expert_created' | 'expert_corrected' | 'existing_annotation_accepted';
export type Surface = { surface: 'mesial' | 'distal'; finding: string; pattern: string; severity: string; annotation_provenance: AnnotationProvenance; rbl_percent: number | null; cej: Landmark; crest: Landmark; root_id: string | null; uncertainty_reasons: string[]; notes: string };
export type Tooth = { tooth_key: string; fdi: string | null; tooth_type: string; root_information: string; annotation_provenance: AnnotationProvenance; roots: { root_id: string; apex: Landmark }[]; surfaces: Surface[]; mask_polygon: Point[] };
export type Assessment = { quality: string; assessability: string; uncertainty_reasons: string[]; comments: string; teeth: Tooth[]; cej_rule_confirmed: boolean; quiz_answers: Record<string, string> };
export type Review = { record_id: string; created_by: string; created_at: string; decision: string; version: number; assessment: Assessment };
export type Account = { code: string; display_name?: string; roles: string[]; qualified: boolean; qualification: string };
export type StudyProgress = {
  counts: Record<string, number>;
  cases: { case_id: string; reviews_complete: boolean; prediction_recorded: boolean; adjudicated: boolean; unassessable: boolean; correspondence_stale: boolean; unresolved_discrepancies: number; released: boolean }[];
  protocol_allows_scoring: boolean; has_evaluation_cases: boolean; scoring_message: string;
  scoring_blockers: { case_id: string; reasons: string[] }[]; generated_at: string; read_only: boolean;
};
export type Study = { study_id: string; title: string; purpose: string; reviewers: string[]; adjudicators: string[]; model: string; checkpoint_identities?: Record<string, { identifier: string; sha256: string }>; protocol: { require_adjudication_before_scoring?: boolean; version: string; instructions: string; approved_by?: string; approval_reference?: string; severity_categories: string[]; severity_definition: string; reference_reviewer: string } };
export type Case = { review_locked?: boolean; dataset_category?: 'denpar' | 'perio_kpt' | 'brar' | 'gingivitis_mgi' | null; age_years?: number | null; case_id: string; width: number; height: number; status: string; eligibility: string; exclusion_reason: string; evaluation_exclusions: string[]; can_compare: boolean; own_latest: Review | null; own_history: Review[]; manifest?: Record<string, unknown>; calibration?: { record_id: string; mm_per_pixel_x: number; mm_per_pixel_y: number } };
export type ModelInstance = { instance_id: number; bbox: number[]; mask_url?: string; landmarks?: { type: string; x: number; y: number; confidence: number }[]; direct_rbl?: unknown };
export type Prediction = { record_id: string; model_name: string; model_version: string; created_at: string; checkpoint_identities: unknown; output: { segmentation: { instances: ModelInstance[] }; landmarks: { instances: ModelInstance[] } | null; upload_testing?: import('../../types').UnifiedModelReviewResponse }; unsupported: string[] };
export type Match = { tooth_key: string; instance_id: number; root_landmark_map: Record<string, string> };
export type ComparisonRow = { case_id: string; tooth_key: string | null; tooth_fdi: string | null; surface: string | null; component: string; expert_reference: unknown; model_prediction: unknown; exclusion_reason: string | null; error_px?: number; dice?: number; iou?: number };
export type Comparison = { reviews: Review[]; reference: Review; prediction: Prediction | null; adjudications: Review[]; matching: { record_id: string; matches: Match[] } | null; discrepancies: { record_id: string; discrepancy_id: string; component: string; category: string; notes: string; status: string; tooth_key: string | null; surface: string | null; comparison_snapshot: ComparisonRow[]; final_adjudicated_reference: unknown }[]; expert_disagreements: { tooth_fdi: string; surface: string; component: string; reviewers: string[]; ratings: unknown[]; adjudication_id: string | null }[]; rows: ComparisonRow[] };

export const blankMark = (): Landmark => ({ state: 'uncertain', point: null, reason: 'Not yet assessed' });
export const blankAssessment = (): Assessment => ({ quality: 'limited', assessability: 'partially_assessable', uncertainty_reasons: ['Not yet assessed'], comments: '', teeth: [], cej_rule_confirmed: false, quiz_answers: {} });
export const blankTooth = (): Tooth => ({ tooth_key: 'tooth-' + crypto.randomUUID().slice(0, 8), fdi: null, tooth_type: 'unknown', root_information: '', annotation_provenance: 'expert_created', roots: [], mask_polygon: [], surfaces: ['mesial', 'distal'].map(side => ({ surface: side as 'mesial' | 'distal', finding: 'indeterminate', pattern: 'indeterminate', severity: 'uncertain', annotation_provenance: 'expert_created', rbl_percent: null, cej: blankMark(), crest: blankMark(), root_id: null, uncertainty_reasons: ['Not yet assessed'], notes: '' })) });

export const validationAuth = (identity: string) => ({ Authorization: identity.startsWith('local:') ? 'Local ' + identity.slice(6) : 'Bearer ' + identity });

export async function validationRequest<T>(token: string, path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(VALIDATION_API + path, { ...init, headers: { ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }), ...init?.headers, ...validationAuth(token) }, cache: 'no-store' });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || 'Request failed'));
  }
  return response.json() as Promise<T>;
}

export function post(body: unknown): RequestInit { return { method: 'POST', body: JSON.stringify(body) }; }
