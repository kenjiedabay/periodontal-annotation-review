import {useMemo, type ReactNode} from 'react';
import type {GingivitisPreviewResponse, MioPreviewResponse, UnifiedModelReviewResponse} from '../types';
import {Caveats, Explain, OrdinalScale, Stat} from './result/ResultKit';
import {MGI_STEPS, RBL_BANDS} from './result/Summaries';
import ModelOutputModule from './ModelOutputModule';
import {usePeriapicalProgression} from './PeriapicalProgression';
import {brarFields, gingivitisFields, periapicalFields} from './clinicalOutputFields';
import SyntheticProgressionPanel from './SyntheticProgressionPanel';
import './result/pipeline.css';


type StageState = 'live' | 'gated' | 'info';

const GATE_REASON = 'Progression forecasting needs matched baseline and follow-up radiographs of the same anatomy, a prespecified time horizon, and a held-out test set. The current models analyse a single image, so no progression or treatment outcome is produced.';
const GINGIVITIS_GATE_REASON = 'Progression forecasting needs serial photographs of the same patient under comparable conditions, treatment records, a prespecified follow-up horizon, and a held-out test set. The current model analyses one photograph, so no progression or treatment outcome is produced.';
const BRAR_GATE_REASON = 'Progression forecasting needs matched baseline and follow-up panoramic radiographs of the same patient, a prespecified follow-up horizon, and a held-out test set. The current model analyses one image, so no progression or treatment outcome is produced.';
const MGI_COLORS = ['#75d5ff', '#69e59b', '#ffd166', '#ff9f43', '#ff5c7a'];
const BRAR_STEPS = [
  {key: 'l1', name: 'Level 1', hint: 'Lowest of three'},
  {key: 'l2', name: 'Level 2', hint: 'Intermediate'},
  {key: 'l3', name: 'Level 3', hint: 'Highest of three'},
];

function Stage({number, title, state, children}: {
  number: string;
  title: string;
  state: StageState;
  children: ReactNode;
}) {
  const stateLabel = state === 'live' ? 'Live model output' : state === 'gated' ? 'Not available' : 'Reference';
  return <section className={`pl-stage pl-${state}`}>
    <header>
      <span className="pl-num">{number}</span>
      <h3>{title}</h3>
      <span className="pl-state">{stateLabel}</span>
    </header>
    <div className="pl-body">{children}</div>
  </section>;
}

const percent = (value?: number | null) => value === null || value === undefined ? '—' : `${value.toFixed(1)}%`;
const readable = (value?: string | null) => (value || 'not assessable').replace(/_/g, ' ');

function downloadJson(name: string, payload: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

export default function PipelineReport({review, imageName, imageSrc, imageFile, onBack, clinicalOutputOnly = false}: {
  review: UnifiedModelReviewResponse;
  imageName: string;
  imageSrc: string;
  imageFile?: File;
  onBack?: () => void;
  clinicalOutputOnly?: boolean;
}) {
  const result = review.connected_perio_kpt;
  const anatomy = review.full_image_anatomy;
  const overall = result.overall_rbl;
  const teeth = result.instances;
  const landmarkCounts = useMemo(() => ({
    acceptable: teeth.reduce((sum, tooth) => sum + tooth.landmarks.filter(point => point.confidence_status === 'acceptable').length, 0),
    total: teeth.reduce((sum, tooth) => sum + tooth.landmarks.length, 0),
  }), [teeth]);
  const bandIndex = overall.best_guess_category
    ? RBL_BANDS.findIndex(band => overall.best_guess_category?.startsWith(band.key))
    : -1;
  const interval = overall.uncertainty_interval_percent;
  const progression = usePeriapicalProgression(review, imageSrc);
  const outputFields = periapicalFields(review, imageSrc, progression, imageFile);

  function exportJson() {
    const payload = {
      image: imageName,
      modality: 'periapical_radiograph',
      generated_at: new Date().toISOString(),
      analysis: {
        bone_loss_pattern: overall.overall_rbl_percent === null ? 'not_assessable' : 'possible',
        overall_rbl_percent: overall.overall_rbl_percent,
        best_guess_band: overall.best_guess_category,
        reliability: overall.status,
        interval_percent: interval ?? null,
        surfaces_used: `${overall.included_surface_count}/${overall.possible_surface_count}`,
        detected_tooth_regions: teeth.length,
        landmarks_above_threshold: `${landmarkCounts.acceptable}/${landmarkCounts.total}`,
      },
      progression: {status: 'not_available', reason: GATE_REASON},
      estimated_outcomes: {status: 'not_available', reason: GATE_REASON},
      localized_measurements: review.localized_rbl ?? null,
      experimental_scenarios: progression.result,
      experimental_radiograph_visualization: progression.visualization,
      model_versions: {
        detector: result.detector_version,
        landmarks: result.landmark_model_version,
        rbl: result.rbl_model_version,
      },
      limitations: result.limitations,
      disclaimer: result.disclaimer,
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = `${result.image_id}-pipeline-report.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  return <section className={`results-page pl ${clinicalOutputOnly ? 'clinical-output-only' : ''}`}>
    <div className="results-heading">
      <div><span className="eyebrow">{clinicalOutputOnly ? 'STEP 7 OF 7' : 'PIPELINE VIEW'}</span><h2>{clinicalOutputOnly ? 'Clinical output' : 'Periodontal analysis pipeline'}</h2><p>{imageName}</p></div>
      {onBack && <button className="secondary-btn" onClick={onBack}>Back to Image Review</button>}
    </div>
    <div className="research-disclaimer"><strong>Experimental research output.</strong> {result.disclaimer}</div>
    <div className="pl-actions">
      <button className="primary-action" onClick={exportJson}>Export report JSON</button>
      <button className="secondary-btn" onClick={() => window.print()}>Print / save as PDF</button>
    </div>

    <Stage number="1" title="Input: dental radiograph" state="live">
      <div className="rk-stats">
        <Stat label="File" value={imageName} />
        <Stat label="Modality" value="Periapical" />
        <Stat label="Size" value={`${result.width}×${result.height} px`} />
      </div>
      <p className="rk-meta">This app does not anonymize images. Upload only anonymized radiographs.</p>
    </Stage>

    <Stage number="2" title="Preprocessing" state="info">
      <ul className="pl-steps">
        <li><span>Grayscale conversion</span><i>APPLIED</i></li>
        <li><span>Tooth crop, 20% margin</span><i>APPLIED</i></li>
        <li><span>Resize (letterbox 256×256)</span><i>APPLIED</i></li>
        <li><span>Scaling (0–1)</span><i>APPLIED</i></li>
        <li className="no"><span>Contrast adjustment</span><i>NOT APPLIED</i></li>
        <li className="no"><span>Noise reduction</span><i>NOT APPLIED</i></li>
        <li className="no"><span>Image enhancement</span><i>NOT APPLIED</i></li>
      </ul>
      <p className="rk-meta">Applied steps describe the landmark and RBL stage. The tooth detector prepares its own input internally. Viewer contrast and brightness controls change the display only.</p>
    </Stage>

    <Stage number="3" title="AI model: analysis module" state="live">
      <div className="pl-grid">
        <div className="pl-card"><h4>3.1 Radiographic pattern screen</h4>
          <b>{overall.overall_rbl_percent === null ? 'Not assessable' : 'Bone-loss pattern may be present'}</b>
          <span>The model estimates radiographic bone loss; it cannot report “healthy.” Low values mean little measured loss, not absence of disease.</span>
        </div>
        <div className="pl-card"><h4>3.2 Localization</h4><b>{teeth.length} tooth region{teeth.length === 1 ? '' : 's'}</b>
          <span>Bone-level line: {anatomy?.model_status || 'unavailable'}.</span>
          <svg className="pl-thumb" viewBox={`0 0 ${result.width} ${result.height}`} role="img" aria-label="Detected tooth regions">
            <image href={imageSrc} width={result.width} height={result.height} />
            {anatomy?.model_status === 'available' && <image href={anatomy.bone_overlay_url} width={result.width} height={result.height} opacity=".7" />}
            {teeth.map(tooth => <rect key={tooth.instance_id} x={tooth.bbox[0]} y={tooth.bbox[1]} width={tooth.bbox[2] - tooth.bbox[0]} height={tooth.bbox[3] - tooth.bbox[1]} fill="none" stroke="#34ed92" strokeWidth={Math.max(2, result.width / 300)} />)}
          </svg>
        </div>
        <div className="pl-card"><h4>3.3 Structural analysis</h4><b>{landmarkCounts.acceptable}/{landmarkCounts.total} landmarks</b>
          <span>CEJ, bone-level, and root points above the confidence threshold across all detected teeth.</span>
        </div>
        <div className="pl-card"><h4>3.4 Descriptive severity band</h4><b>{percent(overall.overall_rbl_percent)} mean bone loss</b>
          <span>{interval ? `Range ${percent(interval[0])}–${percent(interval[1])}. ` : ''}Reliability: {readable(overall.status)}. Research bands, not clinical stages.</span>
        </div>
      </div>
      <OrdinalScale label="Research bone-loss bands" steps={RBL_BANDS} active={bandIndex >= 0 ? bandIndex : null} />
    </Stage>

    <Stage number="4" title="Projected synthetic scenario — left untreated" state="info">
      <SyntheticProgressionPanel candidateRbl={overall.overall_rbl_percent} imageFile={imageFile} />
      <Explain kind="warn" title="Clinical progression remains unavailable"><p>{GATE_REASON}</p><p>The panel is an illustrative synthetic scenario driven by the selected assumption, not a progression prediction from this image.</p></Explain>
    </Stage>

    <Stage number="5" title="Estimated outcomes" state="gated">
      <div className="pl-grid">
        <div className="pl-card off"><h4>5.1 If left untreated</h4><span>Not available</span></div>
        <div className="pl-card off"><h4>5.2 If treated / controlled</h4><span>Not available</span></div>
        <div className="pl-card off"><h4>5.3 Comparison</h4><span>Not available</span></div>
      </div>
      <p className="rk-meta">No treatment recommendation or counterfactual outcome is inferred from this single image.</p>
    </Stage>

    <Stage number="6" title="Model training reference" state="info">
      <table className="pl-table"><tbody>
        <tr><th>Tooth detector</th><td>{result.detector_version}</td></tr>
        <tr><th>Landmark model</th><td>{result.landmark_model_version}</td></tr>
        <tr><th>RBL model</th><td>{result.rbl_model_version} ({readable(result.rbl_model_status)})</td></tr>
      </tbody></table>
      <p className="rk-meta">These are inference-time model identifiers only. Training, validation, and test metrics are not computed from this upload.</p>
    </Stage>

    <Stage number="7" title="Clinical output" state="live">
<ModelOutputModule
  heading="Clinical output"
  model={
    review.localized_rbl?.model_status === 'available'
      ? 'LocalizedUNetV2 / Perio-KPT RBL'
      : 'Perio-KPT RBL'
  }
  tone={
    overall.highest_surface || progression.projected.length
      ? 'caution'
      : 'unavailable'
  }
  fields={outputFields}
/>

{clinicalOutputOnly && (
  <SyntheticProgressionPanel
    candidateRbl={overall.overall_rbl_percent}
    imageFile={imageFile}
  />
)}
      <Explain kind="warn" title="Clinical review required"><p>{overall.recommendation || 'Clinical periodontal examination is required.'} This report does not establish a diagnosis, clinical stage, prognosis, or treatment plan.</p></Explain>
      <Caveats items={result.limitations} />
    </Stage>
  </section>;
}

export function GingivitisPipelineReport({result, mio, imageName, imageSrc, imageFile, onBack, clinicalOutputOnly = false, mioHeatmapUrl, mioHeatmapLabel}: {
  result: GingivitisPreviewResponse;
  mio?: MioPreviewResponse | null;
  imageName: string;
  imageSrc: string;
  imageFile?: File;
  onBack?: () => void;
  clinicalOutputOnly?: boolean;
  /** Optional Grad-CAM overlay for the selected region, shown in clinical-output evidence. */
  mioHeatmapUrl?: string;
  mioHeatmapLabel?: string;
}) {
  if (result.model_status !== 'available') return <div className="save-error" role="alert">Gingivitis model output unavailable. {result.model_error}</div>;
  const detections = result.detections;
  const summary = result.summary;
  const graded = summary?.graded_detection_count ?? detections.filter(detection => detection.label).length;
  const withheld = summary?.uncertain_grade_count ?? detections.length - graded;
  const highest = summary?.highest_visible_mgi ?? null;
  const highestIndex = highest ? Number(highest.replace('MGI', '')) : null;
  const detectionsWithConfidence = detections.filter(detection => detection.region_confidence !== undefined);
  const meanRegionConfidence = detectionsWithConfidence.length
    ? detectionsWithConfidence.reduce((sum, detection) => sum + (detection.region_confidence ?? 0), 0) / detectionsWithConfidence.length
    : null;
  const distribution = detections.reduce<Record<string, number>>((counts, detection) => {
    if (detection.label) counts[detection.label] = (counts[detection.label] || 0) + 1;
    return counts;
  }, {});
  const isTwoStage = result.model_variant?.startsWith('two_stage') ?? false;
  const isYoloRegion = result.model_variant?.startsWith('yolo') ?? false;
  const usesCropClassifier = isTwoStage || isYoloRegion;
  const outputFields = gingivitisFields(result, imageSrc, mioHeatmapUrl, mioHeatmapLabel, mio, imageFile);
  const exportReport = () => downloadJson(`${result.image_id}-pipeline-report.json`, {
    image: imageName,
    modality: 'intraoral_photograph',
    generated_at: new Date().toISOString(),
    analysis: {
      regions_detected: detections.length,
      graded_regions: graded,
      withheld_grades: withheld,
      highest_accepted_mgi: highest,
      mgi_distribution: distribution,
      mean_region_confidence: meanRegionConfidence,
    },
    progression: {status: 'not_available', reason: GINGIVITIS_GATE_REASON},
    estimated_outcomes: {status: 'not_available', reason: GINGIVITIS_GATE_REASON},
    model: {
      version: result.model_version,
      variant: result.model_variant ?? null,
      region_threshold: result.confidence_threshold,
      grade_threshold: result.grade_confidence_threshold ?? null,
      fallback_reason: result.fallback_reason ?? null,
    },
    auxiliary_mio_whole_image_screen: mio?.model_status === 'available' ? mio.prediction ?? null : null,
    limitations: result.limitations ?? [],
    recommendation: result.recommendation,
  });

  return <section className={`results-page pl ${clinicalOutputOnly ? 'clinical-output-only' : ''}`}>
    <div className="results-heading">
      <div><span className="eyebrow">{clinicalOutputOnly ? 'STEP 7 OF 7' : 'PIPELINE VIEW'}</span><h2>{clinicalOutputOnly ? 'Clinical output' : 'Periodontal analysis pipeline · intraoral photo'}</h2><p>{imageName}</p></div>
      {onBack && <button className="secondary-btn" onClick={onBack}>Back to Image Review</button>}
    </div>
    <div className="research-disclaimer"><strong>Experimental research output.</strong> MGI categories and boxes are estimates from visible image features, not a definitive diagnosis.</div>
    <div className="pl-actions"><button className="primary-action" onClick={exportReport}>Export report JSON</button><button className="secondary-btn" onClick={() => window.print()}>Print / save as PDF</button></div>

    <Stage number="1" title="Input: intraoral photograph" state="live">
      <div className="rk-stats"><Stat label="File" value={imageName} /><Stat label="Modality" value="Intraoral photo" /><Stat label="Size" value={`${result.width}×${result.height} px`} /></div>
      <p className="rk-meta">Expected input: {result.expected_input}. This app does not anonymize images; avoid identifiable faces or labels.</p>
    </Stage>

    <Stage number="2" title="Preprocessing" state="info">
      <ul className="pl-steps">
        <li><span>RGB conversion</span><i>APPLIED</i></li>
        <li><span>Downscale to ≤1024 px</span><i>APPLIED</i></li>
        <li><span>Scale pixels to 0–1</span><i>APPLIED</i></li>
        <li><span>{isYoloRegion ? 'YOLO detector resize (640 px)' : 'Detector resize (512–768)'}</span><i>APPLIED</i></li>
        <li className={usesCropClassifier ? '' : 'no'}><span>Region crop, 10% margin → 160×160</span><i>{usesCropClassifier ? 'APPLIED' : 'NOT APPLIED'}</i></li>
        <li className="no"><span>Manual contrast adjustment</span><i>NOT APPLIED</i></li>
        <li className="no"><span>Noise reduction</span><i>NOT APPLIED</i></li>
      </ul>
      <p className="rk-meta">{usesCropClassifier ? `${isYoloRegion ? 'YOLO proposes the region boxes; ' : ''}the MGI classifier receives 0–1 region crops.` : 'The legacy fallback jointly detects and grades regions, so the separate crop-classifier step was not run.'}</p>
    </Stage>

    <Stage number="3" title="AI model: analysis module" state="live">
      <div className="pl-grid">
        <div className="pl-card"><h4>3.1 Visible-region screen</h4><b>{detections.length ? 'Gingival regions detected' : 'No region detected'}</b><span>{detections.length ? 'This screens visible image features; it is not a diagnosis.' : 'This does not rule out inflammation. Image quality and detector sensitivity still apply.'}</span></div>
        <div className="pl-card"><h4>3.2 Localization</h4><b>{isYoloRegion ? 'YOLO: ' : ''}{detections.length} region{detections.length === 1 ? '' : 's'}</b><span>Region threshold {result.confidence_threshold.toFixed(2)}.</span>
          <svg className="pl-thumb" viewBox={`0 0 ${result.width} ${result.height}`} role="img" aria-label="Detected gingival regions">
            <image href={imageSrc} width={result.width} height={result.height} />
            {detections.map(detection => <rect key={detection.detection_id} x={detection.bbox[0]} y={detection.bbox[1]} width={detection.bbox[2] - detection.bbox[0]} height={detection.bbox[3] - detection.bbox[1]} fill="none" stroke={detection.grade_status === 'uncertain' ? '#a7b0bd' : MGI_COLORS[detection.class_id ?? detection.candidate_class_id ?? 0]} strokeWidth={Math.max(2, result.width / 300)} />)}
          </svg>
        </div>
        <div className="pl-card"><h4>3.3 Region grading evidence</h4><b>{graded} graded · {withheld} withheld</b><span>{meanRegionConfidence !== null ? `Mean region confidence ${(meanRegionConfidence * 100).toFixed(0)}%. ` : ''}The Results view uses whole-image MIO attention, separate from MGI region grading.</span></div>
        <div className="pl-card"><h4>3.4 Highest accepted MGI</h4><b>{highest ? highest.replace('MGI', 'MGI ') : 'No accepted grade'}</b><span>{Object.entries(distribution).sort().map(([key, value]) => `${key}: ${value}`).join(' · ') || 'No region reached the grade-confidence threshold.'}</span></div>
      </div>
      <OrdinalScale label="Modified Gingival Index" steps={MGI_STEPS} active={highestIndex} />
      <p className="rk-meta">Connected validation recall for MGI 0 was zero, so a missing MGI 0 does not mean healthy gums.</p>
      <div className="pl-card mio-auxiliary"><h4>Auxiliary MIO whole-image screen</h4>{mio?.model_status === 'available' && mio.prediction ? <><b>{mio.prediction.label} · {(mio.prediction.confidence * 100).toFixed(1)}%</b><span>Separate three-class folder-label research model. This is not an MGI grade, region finding, or diagnosis.</span></> : <><b>Unavailable</b><span>Separate MIO research output was not loaded; MGI regional output is unchanged.</span></>}</div>
    </Stage>

    <Stage number="5" title="Estimated outcomes" state="gated">
      <div className="pl-grid"><div className="pl-card off"><h4>5.1 If left untreated</h4><span>Not available</span></div><div className="pl-card off"><h4>5.2 If treated / controlled</h4><span>Not available</span></div><div className="pl-card off"><h4>5.3 Comparison</h4><span>Not available</span></div></div>
      <p className="rk-meta">No treatment recommendation or counterfactual outcome is inferred from this photograph.</p>
    </Stage>

    <Stage number="6" title="Model training reference" state="info">
      <table className="pl-table"><tbody>
        <tr><th>Model</th><td>{result.model_version}</td></tr><tr><th>Variant</th><td>{result.model_variant ?? '—'}</td></tr>
        <tr><th>Region / grade thresholds</th><td>{result.confidence_threshold.toFixed(2)} / {result.grade_confidence_threshold?.toFixed(2) ?? '—'} (provisional, not clinically calibrated)</td></tr>
        <tr><th>Fallback</th><td>{result.fallback_reason ?? 'None'}</td></tr>
      </tbody></table>
      <p className="rk-meta">These are inference-time model details only. Training, validation, and test metrics are not computed from this upload.</p>
    </Stage>

    <Stage number="7" title="Clinical output" state="live">
      <ModelOutputModule heading="Clinical output" model="Gingivitis screening" tone={highest ? 'neutral' : 'unavailable'} fields={outputFields} />
      <Explain kind="warn" title="Clinical review required"><p>{result.recommendation || 'Professional dental examination is recommended.'} This report does not establish a diagnosis, prognosis, or treatment plan.</p></Explain>
      <Caveats items={result.limitations} />
    </Stage>
  </section>;
}

export type BrarResult = {
  model_status: string;
  model_version?: string;
  input?: {width: number; height: number};
  prediction?: {level: number; confidence: number; probabilities: Record<string, number>};
  limitations?: string[];
};

export function BrarPipelineReport({result, imageName, imageSrc, onBack, clinicalOutputOnly = false}: {result: BrarResult; imageName: string; imageSrc?: string; onBack?: () => void; clinicalOutputOnly?: boolean}) {
  const prediction = result.prediction;
  if (result.model_status !== 'available' || !prediction) return <div className="save-error" role="alert">BRAR model output unavailable.</div>;
  const levelProbability = prediction.probabilities[`level_${prediction.level}`] ?? 0;
  const probabilities = Object.values(prediction.probabilities);
  const maximumProbability = probabilities.length ? Math.max(...probabilities) : 0;
  const mixed = levelProbability < maximumProbability - 1e-6;
  const sorted = [...probabilities].sort((left, right) => right - left);
  const close = !mixed && sorted.length > 1 && sorted[0] - sorted[1] < 0.15;
  const weak = levelProbability < 0.5;
  const uncertain = mixed || close || weak;
  const reading = mixed ? 'Mixed signals: another level has a higher displayed probability.' : weak ? 'Low confidence.' : close ? 'A neighbouring level is almost as likely.' : 'Clear lead over the other levels.';
  const outputFields = brarFields(result, imageSrc);
  const exportReport = () => downloadJson(`${imageName}-pipeline-report.json`, {
    image: imageName,
    modality: 'panoramic_radiograph',
    generated_at: new Date().toISOString(),
    analysis: {predicted_level: prediction.level, probability_of_predicted_level: levelProbability, probabilities: prediction.probabilities, mixed_signals: mixed},
    progression: {status: 'not_available', reason: BRAR_GATE_REASON},
    estimated_outcomes: {status: 'not_available', reason: BRAR_GATE_REASON},
    model_version: result.model_version,
    limitations: result.limitations ?? [],
  });

  return <section className={`results-page pl ${clinicalOutputOnly ? 'clinical-output-only' : ''}`}>
    <div className="results-heading">
      <div><span className="eyebrow">{clinicalOutputOnly ? 'STEP 7 OF 7' : 'PIPELINE VIEW'}</span><h2>{clinicalOutputOnly ? 'Clinical output' : 'Periodontal analysis pipeline · panoramic'}</h2><p>{imageName}</p></div>
      {onBack && <button className="secondary-btn" onClick={onBack}>Back to Image Review</button>}
    </div>
    <div className="research-disclaimer"><strong>Experimental research output.</strong> Whole-image estimate, not a per-tooth measurement, diagnosis, stage, clinical grade, or treatment recommendation.</div>
    <div className="pl-actions"><button className="primary-action" onClick={exportReport}>Export report JSON</button><button className="secondary-btn" onClick={() => window.print()}>Print / save as PDF</button></div>

    <Stage number="1" title="Input: panoramic radiograph" state="live">
      <div className="rk-stats"><Stat label="File" value={imageName} /><Stat label="Modality" value="Panoramic" /><Stat label="Size" value={result.input ? `${result.input.width}×${result.input.height} px` : '—'} /></div>
      <p className="rk-meta">This app does not anonymize images. Upload only anonymized radiographs.</p>
    </Stage>
    <Stage number="2" title="Preprocessing" state="info">
      <ul className="pl-steps">
        <li><span>Grayscale conversion</span><i>APPLIED</i></li><li><span>Resize to 768×384 (bilinear)</span><i>APPLIED</i></li>
        <li><span>Replicate to 3 channels</span><i>APPLIED</i></li><li><span>ImageNet mean/std normalization</span><i>APPLIED</i></li>
        <li className="no"><span>Contrast adjustment</span><i>NOT APPLIED</i></li><li className="no"><span>Noise reduction</span><i>NOT APPLIED</i></li><li className="no"><span>Image enhancement</span><i>NOT APPLIED</i></li>
      </ul>
      <p className="rk-meta">Applied steps match the frozen ordinal 384×768 BRAR checkpoint recipe verified when the model loads.</p>
    </Stage>
    <Stage number="3" title="AI model: analysis module" state="live">
      <div className="pl-grid">
        <div className="pl-card"><h4>3.1 Image-level estimate</h4><b>Ordered level available</b><span>The model rates the whole image on a three-level scale. It does not determine the presence or absence of disease.</span></div>
        <div className="pl-card off"><h4>3.2 Localization</h4><b>Not produced</b><span>The model produces no regions, boxes, or masks.</span></div>
        <div className="pl-card off"><h4>3.3 Structural analysis</h4><b>Not produced</b><span>No landmarks or per-tooth bone-level measurements are produced.</span></div>
        <div className="pl-card"><h4>3.4 Ordered research level</h4><b>Level {prediction.level} of 3</b><span>Probability assigned to this level {(levelProbability * 100).toFixed(1)}%. {reading}</span></div>
      </div>
      <OrdinalScale label="BRAR levels" steps={BRAR_STEPS} active={prediction.level - 1} />
    </Stage>
    <Stage number="4" title="Progression estimation module" state="gated">
      <div className="pl-grid"><div className="pl-card off"><h4>Pattern learning</h4><span>Not enabled</span></div><div className="pl-card off"><h4>Estimated progression</h4><span>Not enabled</span></div></div>
      <Explain kind="warn" title="Why this stage is not produced"><p>{BRAR_GATE_REASON}</p></Explain>
    </Stage>
    <Stage number="5" title="Estimated outcomes" state="gated">
      <div className="pl-grid"><div className="pl-card off"><h4>5.1 If left untreated</h4><span>Not available</span></div><div className="pl-card off"><h4>5.2 If treated / controlled</h4><span>Not available</span></div><div className="pl-card off"><h4>5.3 Comparison</h4><span>Not available</span></div></div>
      <p className="rk-meta">No treatment recommendation or counterfactual outcome is inferred from this panoramic image.</p>
    </Stage>
    <Stage number="6" title="Model training reference" state="info">
      <table className="pl-table"><tbody><tr><th>Model</th><td>{result.model_version ?? '—'}</td></tr><tr><th>Recipe</th><td>Ordinal ResNet-18, 384×768 input</td></tr><tr><th>Evidence boundary</th><td>Patient grouping unverified; recorded holdout was a second test exposure</td></tr></tbody></table>
      <p className="rk-meta">These are model provenance details only. Training, validation, and test metrics are not computed from this upload.</p>
    </Stage>
    <Stage number="7" title="Clinical output" state="live">
      <ModelOutputModule heading="Clinical output" model="BRAR" tone={uncertain ? 'caution' : 'neutral'} fields={outputFields} />
      <Explain kind="warn" title="Clinical review required"><p>Clinical periodontal examination is required. This report does not establish a diagnosis, prognosis, or treatment plan.</p></Explain>
      <Caveats items={result.limitations} />
    </Stage>
  </section>;
}
