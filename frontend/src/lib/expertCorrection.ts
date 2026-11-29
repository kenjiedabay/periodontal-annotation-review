export const CORRECTION_API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8000';
export type Point = [number, number];
export type Mark = { annotation_id: string; label: 'cej' | 'apex' | 'bone_crest' | 'bone_line'; state: 'visible' | 'not_visible' | 'uncertain' | 'not_applicable' | 'rejected'; points: Point[]; tooth_ids: string[]; surface: string; reviewed: boolean; note: string };
export type Visit = { record_reference: string; visit_date: string; tooth_fdi: string; site: string; cal_mm: number | null; probing_depth_mm: number | null; bleeding_on_probing: boolean | null; treatment_context: string };
export type Clinical = { patient_group_id: string; clinician_id: string; record_reference: string; examination_date: string | null; diagnosis: string; stage: string; grade: string; visits: Visit[]; notes: string };
export type CorrectionForm = { annotations: Mark[]; quality: string; decision: string; notes: string; clinical: Clinical };
export type SavedCorrection = CorrectionForm & { record_id: string; created_at: string; clinical_evidence_status: { diagnosis: string; severity: string; progression_forecast: string; longitudinal_pairs: { tooth_fdi: string; site: string; interval_days: number; cal_change_mm: number }[] }; comparison: { items: { annotation_id: string; change: string; mean_vertex_displacement_px: number | null }[] } };
export type BatchEntry = { case_id: string; source_id: string; partition: string; latest: Pick<SavedCorrection, 'record_id' | 'decision' | 'created_at'> | null };
export type CaseData = { source: { case_id: string; width: number; height: number; image_hash: string; annotation_hash: string; annotations: Mark[] }; latest: SavedCorrection | null; version_count: number };
export type Batch = { batch_id: string; entries: BatchEntry[]; readiness: Record<string, unknown> };
export const blankClinical = (): Clinical => ({ patient_group_id: '', clinician_id: '', record_reference: '', examination_date: null, diagnosis: 'not_available', stage: 'not_available', grade: 'not_available', visits: [], notes: '' });
export const labelName = (label: string) => ({ cej: 'CEJ', apex: 'Root apex', bone_crest: 'Bone crest', bone_line: 'Bone line' }[label] || label);
export const decisionName = (value?: string) => ({ draft: 'In progress', approved: 'Approved', needs_second_review: 'Needs second review', excluded: 'Excluded' }[value || ''] || 'Not started');
export async function correctionRequest(path: string, body?: unknown) {
  const response = await fetch(`${CORRECTION_API}/api/expert-correction${path}`, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : result.detail?.map((x: { msg: string }) => x.msg).join('; ') || 'Request failed');
  return result;
}
