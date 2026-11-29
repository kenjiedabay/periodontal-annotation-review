import { useState } from 'react';
import ReviewFoundationPanel from './ReviewFoundationPanel';
import type { ReviewMode, ReviewState } from '../lib/reviewFoundation';

type Step = 'dataset' | 'independent' | 'model' | 'decision';

interface Props {
  imageId: string;
  imageSrc: string;
  imageFile: File;
  width: number;
  height: number;
  mode: ReviewMode;
  caseLabel: string;
  partition?: string;
  visibleToothCount?: number;
  onBack: () => void;
  onState: (state: ReviewState) => void;
}

const steps: Array<{ id: Step; label: string }> = [
  { id: 'dataset', label: 'Dataset check' },
  { id: 'independent', label: 'Expert review' },
  { id: 'model', label: 'Model comparison' },
  { id: 'decision', label: 'Final decision' },
];

export default function UnifiedExpertWorkflow(props: Props) {
  const [step, setStep] = useState<Step>('dataset');
  const [datasetDecision, setDatasetDecision] = useState<'eligible' | 'needs_review' | 'not_available' | ''>('');
  const [reviewState, setReviewState] = useState<ReviewState | null>(null);
  const stepIndex = steps.findIndex(item => item.id === step);
  const canOpen = (target: Step) => {
    const targetIndex = steps.findIndex(item => item.id === target);
    if (target === 'dataset' || targetIndex <= stepIndex) return true;
    if (!datasetDecision) return false;
    if (target === 'model' || target === 'decision') return Boolean(reviewState?.revealed);
    return true;
  };

  function handleState(state: ReviewState) {
    setReviewState(state);
    props.onState(state);
    if (state.revealed && step === 'independent') setStep('model');
  }

  return <section className="unified-workflow">
    <header className="unified-workflow-header">
      <div>
        <span className="eyebrow">INDIVIDUAL CASE REVIEW</span>
        <h2>Review this image and its model output</h2>
        <p>{props.caseLabel} · {props.partition || 'Research case'} · {props.imageId}</p>
      </div>
      <button className="secondary-btn" onClick={props.onBack}>Back to case</button>
    </header>

    <nav className="unified-stepper" aria-label="Expert validation steps">
      {steps.map((item, index) => <button key={item.id} className={step === item.id ? 'active' : ''} disabled={!canOpen(item.id)} onClick={() => setStep(item.id)}>
        <span>{index + 1}</span><strong>{item.label}</strong>
      </button>)}
    </nav>

    {step === 'dataset' && <section className="unified-guidance">
      <div><span className="eyebrow">STEP 1 · DATASET CHECK</span><h3>Confirm what this case is allowed to support</h3><p>Check the source image and metadata before viewing model output. This records dataset suitability; it does not turn structural annotations into disease labels.</p></div>
      <dl className="dataset-checklist">
        <div><dt>Source image</dt><dd>Loaded · original preserved</dd></div>
        <div><dt>Partition</dt><dd>{props.partition || 'Not available'}</dd></div>
        <div><dt>Visible teeth</dt><dd>{props.visibleToothCount ?? 'Not available'}</dd></div>
        <div><dt>Patient independence</dt><dd>UNVERIFIED unless established by the dataset manifest</dd></div>
      </dl>
      <label className="dataset-decision"><span className="eyebrow">CASE ELIGIBILITY FOR THIS REVIEW</span><select value={datasetDecision} onChange={event => setDatasetDecision(event.target.value as typeof datasetDecision)}><option value="">Select one</option><option value="eligible">Eligible for this review</option><option value="needs_review">Needs dataset review before use</option><option value="not_available">Not available / insufficient evidence</option></select><small>This is a dataset gate, not a clinical label. Keep “Needs review” or “Not available” when provenance, correspondence, or patient independence is unresolved.</small></label>
      <div className="unified-actions"><button className="primary-action" disabled={!datasetDecision || datasetDecision !== 'eligible'} onClick={() => setStep(props.mode === 'independent_evaluation' ? 'independent' : 'model')}>{props.mode === 'independent_evaluation' ? 'Start blinded expert review' : 'Review model output with expert correction'} →</button></div>
    </section>}

    {step === 'independent' && <section className="unified-guidance"><div><span className="eyebrow">STEP 2 · INDEPENDENT REVIEW</span><h3>Annotate before seeing the model</h3><p>Save the expert annotation first. The model stays hidden until the independent record is saved, preventing confirmation bias.</p></div><button className="secondary-btn" onClick={() => setStep('dataset')}>← Dataset check</button></section>}
    {step === 'model' && <section className="unified-guidance"><div><span className="eyebrow">STEP 3 · MODEL COMPARISON</span><h3>Correct the model output, then record uncertainty</h3><p>Compare the raw prediction with the original radiograph. Save corrections as a separate expert version. Predictions remain provisional structural findings, not diagnosis or staging.</p></div></section>}
    {step === 'decision' && <section className="unified-guidance"><div><span className="eyebrow">STEP 4 · FINAL DECISION</span><h3>Approve, reject, or keep the case uncertain</h3><p>Use the final decision below only after reviewing the source, independent annotation, and model correction. “Uncertain” and “Needs revision” are valid outcomes.</p></div></section>}

    <ReviewFoundationPanel {...props} onBack={props.onBack} onState={handleState} />
  </section>;
}
