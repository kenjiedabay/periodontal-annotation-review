export interface Point {
  x: number;
  y: number;
}

export interface ToothInstance {
  instance_id: number;
  confidence: number;
  /** Original-image pixels, [left, top, right, bottom]. */
  bbox: [number, number, number, number];
  /** PNG data URL: opaque foreground, transparent background. */
  mask_url: string;
}

export interface ToothSegmentationResponse {
  image_id: string;
  task: 'tooth_instance_segmentation';
  model_status: 'available' | 'unavailable';
  model_version: string;
  confidence_threshold: number;
  model_error?: string;
  width: number;
  height: number;
  instances: ToothInstance[];
  ground_truth: { split: string; mask_urls: string[]; source: string } | null;
}

export interface PerioKptPreviewResponse {
  image_id: string;
  task: 'connected_perio_kpt_research_preview';
  model_status: 'available' | 'unavailable';
  detector_status: 'available' | 'unavailable';
  detector_version: string;
  landmark_model_version: string;
  landmark_postprocess_version?: string;
  landmark_confidence_thresholds?: Record<string,number>;
  rbl_model_status: 'available' | 'unavailable';
  rbl_model_version: string;
  rbl_model_error?: string;
  model_error?: string;
  width: number;
  height: number;
  disclaimer: string;
  limitations: string[];
  overall_rbl: {
    status: 'acceptable'|'uncertain'|'not_assessable';
    overall_rbl_percent: number|null;
    category: string|null;
    best_guess_category: string|null;
    uncertainty_interval_percent?: [number,number];
    included_surface_count: number;
    possible_surface_count: number;
    highest_surface?: {instance_id:number;surface:'mesial'|'distal';rbl_percent:number};
    aggregation?: string;
    scope?: string;
    wording?: string;
    recommendation?: string;
    reason?: string;
    clinical_periodontitis_stage:null;
  };
  instances: Array<{
    instance_id: number;
    detector_confidence?: number;
    bbox: [number, number, number, number];
    expanded_bbox: [number, number, number, number] | null;
    root_class: 'unknown';
    error?: string;
    landmarks: Array<{type:string;x?:number;y?:number;confidence:number;confidence_threshold?:number;confidence_status:'acceptable'|'uncertain';withheld_reason?:string|null}>;
    measurements: Record<'mesial'|'distal', {status:string;reason:string;preliminary_rbl_range_percent?:[number,number];surface_root_percent?:number;central_root_percent?:number}>;
    direct_rbl: Record<'mesial'|'distal', {status:'acceptable'|'uncertain'|'unavailable';reason?:string;rbl_percent?:number;category?:string|null;best_guess_category?:string;uncertainty_interval_percent?:[number,number];root_class_range_percent?:[number,number];wording?:string;recommendation?:string;clinical_stage?:null;experimental?:boolean}>;
    radiographic_periodontal_guess: {status:'experimental_guess'|'not_assessable';category:string|null;highest_estimated_surface?:'mesial'|'distal';highest_rbl_percent?:number;reliability?:'acceptable'|'uncertain';wording?:string;recommendation?:string;reason?:string;clinical_periodontitis_stage:null};
  }>;
}

export interface FullImageAnatomyResponse {
  model_status: 'available'|'unavailable'; model_error?: string; width: number; height: number;
  bone_overlay_url: string; bone_threshold: number; landmark_threshold: number;
  points: {cej:Array<{x:number;y:number;confidence:number}>;apex:Array<{x:number;y:number;confidence:number}>};
  model_versions: {bone_level:string;key_points:string}; scope: string;
}

export interface UnifiedModelReviewResponse {
  image_id:string; task:'unified_research_annotation_review';
  connected_perio_kpt:PerioKptPreviewResponse; full_image_anatomy:FullImageAnatomyResponse;
  localized_rbl?: import('./lib/rblScenarios').LocalizedBatch;
  separation:{datasets_merged:false;checkpoints_modified:false;expert_annotations_are_model_outputs:false};
  disclaimer:string;
}

export interface SyntheticProgressionResponse {
  status: 'SIMULATED';
  model_status: 'SYNTHETIC_DEMONSTRATION_ONLY';
  scenario: 'stable' | 'slow_change' | 'faster_change';
  horizon_months: 60;
  simulated_rbl_percent_at_horizon: number;
  simulated_change_percentage_points: number;
  clinical_progression_prediction: string;
  disclaimer: string;
  trajectory: Array<{ time_months: number; simulated_rbl_percent: number; status: string }>;
}

export interface GingivitisPreviewResponse {
  image_id: string;
  task: 'gingivitis_intraoral_photo_screening';
  model_status: 'available' | 'unavailable';
  model_error?: string;
  model_version: string;
  confidence_threshold: number;
  width: number;
  height: number;
  expected_input: string;
  device?: string;
  model_variant?: string | null;
  fallback_reason?: string | null;
  grade_confidence_threshold?: number;
  grade_threshold_status?: string;
  detections: Array<{
    detection_id: number;
    bbox: [number, number, number, number];
    class_id: number | null;
    label: 'MGI0' | 'MGI1' | 'MGI2' | 'MGI3' | 'MGI4' | null;
    category: string;
    confidence: number;
    grade_status?: 'available' | 'uncertain' | 'legacy_joint_score';
    candidate_class_id?: number;
    candidate_label?: 'MGI0' | 'MGI1' | 'MGI2' | 'MGI3' | 'MGI4';
    region_confidence?: number;
    grade_confidence?: number;
    grade_probabilities?: Partial<Record<'MGI0'|'MGI1'|'MGI2'|'MGI3'|'MGI4',number>>;
  }>;
  summary?: { detection_count: number; graded_detection_count?: number; uncertain_grade_count?: number; highest_visible_mgi: string | null; highest_visible_category: string | null };
  screening_wording?: string;
  recommendation?: string;
  limitations?: string[];
}

export interface GingivitisGradcamResponse {
  status: 'available' | 'unavailable';
  detection_id: number;
  reason?: string;
  overlay_url?: string;
  scope?: string;
  target_label?: 'MGI0'|'MGI1'|'MGI2'|'MGI3'|'MGI4';
  region_confidence?: number;
  grade_confidence?: number;
  bbox?: [number,number,number,number];
}

export interface MioPreviewResponse {
  image_id: string;
  task: 'mio_three_class_whole_image_research_screen';
  model_status: 'available' | 'unavailable'; model_version: string; model_error?: string;
  labels: string[];
  prediction?: {label: 'gingivitis'|'periodontitis'|'healthy'; confidence: number; probabilities: Record<string, number>};
  limitations: string[];
}

export interface MioGradcamResponse {
  image_id: string;
  status: 'available' | 'unavailable';
  model_version: string;
  reason?: string;
  scope: string;
  target_label?: 'gingivitis'|'periodontitis'|'healthy';
  confidence?: number;
  overlay_url?: string;
}

export interface GingivitisEducationScenariosResponse {
  status: 'available';
  scope: string;
  lower_inflammation_reference: { image_data_url: string; pair_id: string; baseline_id: string; source: string; headline: string; text: string };
  worsening_illustration: { image_data_url: string; pair_id: string; baseline_id: string; source: string; headline: string; text: string };
  disclaimer: string;
}

export interface GingivitisSyntheticScenarioResponse {
  status: 'SYNTHETIC_EDUCATION_ONLY';
  scenario: 'lower_inflammation_reference' | 'worsening_inflammation';
  image_data_url: string;
  disclaimer: string;
  source_provenance: string;
}

export type LandmarkKey = 'cej' | 'bone' | 'apex';

export type ToothStatus = 'confirmed' | 'corrected' | 'annotated_from_scratch';

export type SeverityBucket = 'none' | 'mild' | 'moderate' | 'severe' | 'unknown';

/** One tooth side currently being reviewed in the viewer (working, in-memory state). */
export interface Tooth {
  /** Stable identity for React keys / state updates. Independent of the editable label below. */
  uid: string;
  /** Editable human label, e.g. "36-distal". */
  id: string;
  cej: Point;
  bone: Point;
  apex: Point;
  /** True if these coordinates came from a pasted model-prediction JSON rather than "+ Add tooth". */
  fromPrediction: boolean;
  /** True once the dentist has dragged any point away from its loaded position. */
  wasEdited: boolean;
  notes: string;
}

/** One row of the append-only, persisted validated dataset. */
export interface ValidatedRecord {
  id: string;
  imageName: string;
  toothId: string;
  cej: Point;
  bone: Point;
  apex: Point;
  severityPct: number | null;
  severityBucket: SeverityBucket;
  status: ToothStatus;
  notes: string;
  timestamp: number;
}

/** Shape expected when pasting a model's prediction output into the "Review" tab. */
export interface PredictionToothInput {
  tooth_id?: string;
  cej: [number, number];
  bone_intersection: [number, number];
  apex: [number, number];
}

export interface PredictionPayload {
  image_name?: string;
  teeth: PredictionToothInput[];
}

export type DiseaseStatus = 'Present' | 'Absent' | 'Uncertain';
export type AnnotationSeverity = 'Mild' | 'Moderate' | 'Severe' | 'Cannot determine';
export type AnnotationMethod = 'Bounding box' | 'Polygon / freehand region';
export type ValidationStatus = 'Pending' | 'Validated' | 'Needs Revision' | 'Uncertain';

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SpatialAnnotation {
  method: AnnotationMethod;
  boundingBox: BoundingBox | null;
  polygon: Point[];
}

export interface AnnotationDraft {
  status: DiseaseStatus;
  teeth: string[];
  severity: AnnotationSeverity;
  findings: string[];
  notes: string;
  region: AnnotationMethod;
  spatial: SpatialAnnotation;
  validated: boolean;
  savedAt?: string;
  validationStatus: ValidationStatus;
  validationTimestamp?: string;
}

export interface AnnotationPayload {
  image_id: string;
  disease_status: Lowercase<DiseaseStatus>;
  affected_teeth: string[];
  severity: 'mild' | 'moderate' | 'severe' | 'cannot_determine';
  findings: string[];
  regions: Array<{ type: 'bounding_box' | 'polygon' | 'freehand'; coordinates: number[] | number[][] }>;
  expert_comment: string;
  expert_validated: boolean;
  validation_status: 'pending' | 'validated' | 'needs_revision' | 'uncertain';
  validation_timestamp?: string;
}

export interface StructuralAnalysisResponse {
  image_id: string;
  ground_truth: { expert_validated: boolean; findings: string[]; regions: AnnotationPayload['regions'] } | null;
  preliminary_result: string | null;
  model_prediction: string | null;
  analysis_status: 'ground_truth_only' | 'model_unavailable';
}

export interface ModelAnalysisResponse {
  image_id: string;
  model_status: 'available' | 'unavailable';
  disease_prediction: { label: string | null; confidence: number | null };
  region_prediction: { status: string | null; confidence: number | null };
  severity_prediction: { label: string | null; confidence: number | null };
  structural_findings: string[];
  progression: { status: 'unsupported' | 'unavailable'; reason: string };
  research_only: boolean;
}

export interface StructuralAuditRecord {
  available: boolean;
  reason?: string;
  image: { image_id: string; filename: string; width: number; height: number };
  tooth_masks: Array<{ filename: string; url: string; width: number; height: number; nonzero_pixels: number }>;
  radiograph_mask: { url: string; width: number; height: number; nonzero_pixels: number } | null;
  coco_annotations: Array<{ id: number; bbox: number[]; segmentation: number[][]; image_id: number; category_id: number }>;
  keypoints: { Image_id: string; bboxes: number[][]; CEJ_Points: number[][]; Apex_Points: number[][] } | null;
  bone_lines: { Image_id: string; Num_of_Bone_Lines: number; Bone_Lines: number[][][] } | null;
  characteristics: Record<string, string> | null;
  issues: Array<{ image_id: string; category: string; message: string; source: string }>;
  correspondence: { image_id: string; status: string; relationships: Array<{ name: string; status: 'confirmed' | 'uncertain' | 'missing' | 'not_applicable'; evidence: string; unresolved_reason: string }>; missing_landmarks: string[]; suspicious_mappings: string[]; review_items: Record<string, Array<{ id: string; status: 'confirmed' | 'uncertain' | 'missing' | 'not_applicable'; bbox_xyxy?: number[] | null; point?: number[]; bbox_candidates?: string[] }> > };
  source_preserved: boolean;
}
