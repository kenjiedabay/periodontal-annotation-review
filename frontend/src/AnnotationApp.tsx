import { useCallback, useEffect, useState } from 'react';
import ThesisNavigation from './components/ThesisNavigation';
import ExpertAnnotationPanel from './components/ExpertAnnotationPanel';
import SimpleValidation from './features/expert-validation/SimpleValidation';
import ExpertEvaluationWorkspace from './features/expert-validation/ExpertEvaluationWorkspace';
import DatasetValidationQueue from './components/DatasetValidationQueue';
import ExpertCorrectionWorkspace from './components/ExpertCorrectionWorkspace';
import ExpertValidationPanel from './components/ExpertValidationPanel';
import ResultsPanel from './components/ResultsPanel';
import StructuralAuditViewer from './components/StructuralAuditViewer';
import AnnotationCanvas from './components/annotation/AnnotationCanvas';
import UnifiedExpertWorkflow from './components/UnifiedExpertWorkflow';
import AssociationReviewPanel from './components/AssociationReviewPanel';
import LegacySurfaceRecordsPanel from './components/LegacySurfaceRecordsPanel';
import AnatomicalOverlayPanel from './components/AnatomicalOverlayPanel';
import GroundTruthPilotPanel from './components/GroundTruthPilotPanel';
import PerioKptExpertReviewPanel from './components/PerioKptExpertReviewPanel';
import PerioKptPreviewPanel from './components/PerioKptPreviewPanel';
import GingivitisPreviewPanel from './components/GingivitisPreviewPanel';
import BrarPreviewPanel from './components/BrarPreviewPanel';
import { getHistory, registerSource, type ReviewMode, type ReviewState } from './lib/reviewFoundation';
import type { AnnotationDraft } from './types';

const blankAnnotation: AnnotationDraft = {
  status: 'Uncertain',
  teeth: [],
  severity: 'Cannot determine',
  findings: [],
  notes: '',
  region: 'Bounding box',
  spatial: { method: 'Bounding box', boundingBox: null, polygon: [] },
  validated: false,
  validationStatus: 'Pending',
};

type LoadedImage = { file: File; src: string; width: number; height: number; source: 'library' | 'upload'; modality?: SupportedModality };
type LibraryCase = { source_partition: 'Training' | 'Validation'; source_image_id: string; stable_image_id: string; arch: string; site: string; visible_tooth_count: number };
const API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8000';

type SupportedModality = 'periapical' | 'panoramic' | 'intraoral';

async function validateUploadedImage(file: File): Promise<SupportedModality> {
  const body = new FormData();
  body.append('file', file);
  const response = await fetch(`${API}/api/image-intake/validate`, { method: 'POST', body });
  if (response.ok) {
    const payload = await response.json() as { modality?: SupportedModality };
    if (payload.modality === 'periapical' || payload.modality === 'panoramic' || payload.modality === 'intraoral') return payload.modality;
    throw new Error('The uploaded image could not be validated. Please try again.');
  }
  let message = 'Invalid image. Please upload a periapical or panoramic radiograph, or an intraoral photograph.';
  try {
    const payload = await response.json() as { detail?: string };
    if (payload.detail) message = payload.detail;
  } catch { /* Keep the actionable fallback message. */ }
  throw new Error(message);
}

function readImage(file: File, source: LoadedImage['source'], modality?: SupportedModality): Promise<LoadedImage> {
  return new Promise((resolve, reject) => {
    const src = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => resolve({ file, src, width: image.naturalWidth, height: image.naturalHeight, source, modality });
    image.onerror = () => { URL.revokeObjectURL(src); reject(new Error(`Could not decode ${file.name}.`)); };
    image.src = src;
  });
}

export default function AnnotationApp() {
  const [expertStudyMode, setExpertStudyMode] = useState(() => !new URLSearchParams(window.location.search).get('pilot') || new URLSearchParams(window.location.search).get('pilot') === 'expert-validation');
  const [modelExpertEvaluationMode, setModelExpertEvaluationMode] = useState(() => new URLSearchParams(window.location.search).get('pilot') === 'model-expert-evaluation');
  const [datasetQueueMode, setDatasetQueueMode] = useState(() => ['dataset-validation', 'expert-correction'].includes(new URLSearchParams(window.location.search).get('pilot') || ''));
  const [datasetInventoryMode, setDatasetInventoryMode] = useState(() => new URLSearchParams(window.location.search).get('pilot') === 'dataset-inventory');
  const [groundTruthPilotMode, setGroundTruthPilotMode] = useState(() => new URLSearchParams(window.location.search).get('pilot') === 'ground-truth-v1');
  const [perioKptReviewMode, setPerioKptReviewMode] = useState(() => new URLSearchParams(window.location.search).get('pilot') === 'perio-kpt-expert-review');
  const [images, setImages] = useState<LoadedImage[]>([]);
  const [imageIndex, setImageIndex] = useState(0);
  const [annotation, setAnnotation] = useState<AnnotationDraft>(blankAnnotation);
  const [error, setError] = useState<string | null>(null);
  const [savedMessage, setSavedMessage] = useState<string | null>(null);
  const [isValidatingUpload, setIsValidatingUpload] = useState(false);
  const [validationMode, setValidationMode] = useState(false);
  const [resultsMode, setResultsMode] = useState(false);
  const [structuralAuditMode, setStructuralAuditMode] = useState(false);
  const [spatialMode, setSpatialMode] = useState(false);
  const [versionedMode, setVersionedMode] = useState(false);
  const [associationMode, setAssociationMode] = useState(false);
  const [legacySurfaceMode, setLegacySurfaceMode] = useState(false);
  const [anatomicalOverlayMode, setAnatomicalOverlayMode] = useState(false);
  const [rblPreviewMode, setRblPreviewMode] = useState(false);
  const [gingivitisPreviewMode, setGingivitisPreviewMode] = useState(false);
  const [brarPreviewMode, setBrarPreviewMode] = useState(false);
  const [annotationMode, setAnnotationMode] = useState(false);
  const [caseLibrary, setCaseLibrary] = useState<LibraryCase[]>([]);
  const [caseFilter, setCaseFilter] = useState<'All' | 'Training' | 'Validation'>('All');
  const [caseLoading, setCaseLoading] = useState('');
  const [workflow, setWorkflow] = useState<'image-review' | 'exploratory'>(() => new URLSearchParams(window.location.search).get('pilot') === 'individual-review' ? 'image-review' : 'exploratory');
  const [intakeReviewMode, setIntakeReviewMode] = useState<ReviewMode>('ai_assisted');
  const [imageReviewModes, setImageReviewModes] = useState<Record<string, ReviewMode>>({});
  const [reviewStates, setReviewStates] = useState<Record<string, ReviewState>>({});
  const updateReviewState = useCallback((state: ReviewState) => setReviewStates(current => ({ ...current, [state.image_id]: state })), []);
  const currentImage = images[imageIndex];
  const currentLibraryCase = currentImage ? caseLibrary.find(entry => entry.source_image_id === imageId(currentImage.file)) : undefined;
  useEffect(() => { fetch(`${API}/api/stage2c/queue`).then(response => response.ok ? response.json() : Promise.reject(new Error('Case library unavailable'))).then(data => setCaseLibrary(data.entries || [])).catch(() => setCaseLibrary([])); }, []);

  if (expertStudyMode) return <><ThesisNavigation active="evaluation" /><SimpleValidation onExit={() => { window.history.replaceState(null, '', '?pilot=upload-testing'); setExpertStudyMode(false); }} /></>;
  if (modelExpertEvaluationMode) return <><ThesisNavigation active="evaluation" /><ExpertEvaluationWorkspace onExit={() => { window.history.replaceState(null, '', '?pilot=upload-testing'); setModelExpertEvaluationMode(false); }} /></>;
  if (groundTruthPilotMode) return <><ThesisNavigation active="dataset" /><GroundTruthPilotPanel onExit={() => { window.history.replaceState(null, '', window.location.pathname); setGroundTruthPilotMode(false); }} /></>;
  if (datasetInventoryMode) return <><ThesisNavigation active="dataset" /><DatasetValidationQueue onExit={() => { window.history.replaceState(null, '', '?pilot=dataset-validation'); setDatasetInventoryMode(false); setDatasetQueueMode(true); }} /></>;
  if (datasetQueueMode) return <><ThesisNavigation active="dataset" /><ExpertCorrectionWorkspace onExit={() => { window.history.replaceState(null, '', window.location.pathname); setDatasetQueueMode(false); }} onInventory={() => { window.history.replaceState(null, '', '?pilot=dataset-inventory'); setDatasetQueueMode(false); setDatasetInventoryMode(true); }} /></>;
  if (perioKptReviewMode) return <><ThesisNavigation active="dataset" /><PerioKptExpertReviewPanel onExit={() => { window.history.replaceState(null, '', window.location.pathname); setPerioKptReviewMode(false); }} /></>;

  async function loadFiles(files: File[], reviewMode: ReviewMode, source: LoadedImage['source']) {
    if (!files.length) { setError('Choose one or more image files.'); return; }
    setError(null);
    setSavedMessage(null);
    if (source === 'upload') setIsValidatingUpload(true);
    try {
      const modalities = source === 'upload' ? await Promise.all(files.map(validateUploadedImage)) : [];
      const loaded = await Promise.all(files.map((file, index) => readImage(file, source, modalities[index])));
      let registered: Array<readonly [string, ReviewState]> = [];
      let registrationError: string | null = null;
      try {
        registered = await Promise.all(loaded.map(async image => {
          const id = imageId(image.file);
          await registerSource(id, image.file, reviewMode, 'case library or exploratory intake');
          return [id, (await getHistory(id)).review_state] as const;
        }));
      } catch (failure) {
        registrationError = failure instanceof Error ? failure.message : 'Versioned source registration failed.';
      }
      const registeredAll = !registrationError;
      setImageReviewModes(registeredAll
        ? Object.fromEntries(registered.map(([id, state]) => [id, state.mode]))
        : Object.fromEntries(loaded.map(image => [imageId(image.file), reviewMode])));
      setReviewStates(registeredAll ? Object.fromEntries(registered) : {});
      images.forEach((image) => URL.revokeObjectURL(image.src));
      setImages(loaded);
      setImageIndex(0);
      setAnnotation(blankAnnotation);
      setValidationMode(false);
      setResultsMode(false);
      setStructuralAuditMode(false);
      setSpatialMode(false);
      setAnatomicalOverlayMode(false);
      setRblPreviewMode(source === 'upload' && modalities[0] === 'periapical');
      setGingivitisPreviewMode(source === 'upload' && modalities[0] === 'intraoral');
      setAnnotationMode(false);
      setVersionedMode(source === 'library' && registeredAll);
      setSavedMessage(null);
      setError(registrationError ? `Versioned registration failed: ${registrationError}. Local legacy viewing remains available; AI controls are disabled.` : null);
      if (source === 'upload' && !registrationError) {
        const labels = [...new Set(modalities)].map(value => value === 'periapical' ? 'periapical radiograph' : value === 'panoramic' ? 'panoramic radiograph' : 'intraoral photograph');
        setSavedMessage(`Upload validated: ${labels.join(' and ')}.`);
      }
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'One of the selected images could not be read.');
    } finally {
      if (source === 'upload') setIsValidatingUpload(false);
    }
  }

  async function handleFiles(fileList: FileList | null) {
    if (!fileList) return;
    const selected = Array.from(fileList);
    if (selected.some(file => !file.type.startsWith('image/'))) {
      setError('Invalid image. Please upload a periapical or panoramic radiograph, or an intraoral photograph.');
      return;
    }
    await loadFiles(selected, intakeReviewMode, 'upload');
  }

  async function openLibraryCase(entry: LibraryCase) {
    setCaseLoading(entry.stable_image_id); setError(null);
    try {
      const imageEndpoint = entry.source_partition === 'Validation'
        ? `${API}/structural-audit/${entry.source_image_id}/image`
        : `${API}/api/stage2c/images/${entry.source_partition}/${entry.source_image_id}`;
      const response = await fetch(imageEndpoint);
      if (!response.ok) throw new Error('The selected case image could not be loaded.');
      const blob = await response.blob();
        // Preserve the source image id. Downstream review and audit endpoints
        // use this id (for example, Validation case 496), so adding the
        // partition prefix here would turn it into an invalid id.
        const file = new File([blob], `${entry.source_image_id}.jpg`, { type: blob.type || 'image/jpeg' });
      await loadFiles([file], intakeReviewMode, 'library');
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Case could not be opened.'); }
    finally { setCaseLoading(''); }
  }

  function selectImage(index: number) {
    setImageIndex(index);
    setAnnotation(blankAnnotation);
    setValidationMode(false);
    setResultsMode(false);
    setStructuralAuditMode(false);
    setSpatialMode(false);
    setAnatomicalOverlayMode(false);
    setRblPreviewMode(images[index].source === 'upload' && images[index].modality === 'periapical');
    setGingivitisPreviewMode(images[index].source === 'upload' && images[index].modality === 'intraoral');
    setAnnotationMode(false);
    setVersionedMode(images[index].source === 'library' && Boolean(reviewStates[imageId(images[index].file)]));
    setSavedMessage(null);
  }

  function imageId(file: File): string {
    return file.name.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_-]+/g, '-');
  }

  function updateAnnotation(patch: Partial<AnnotationDraft>) {
    setAnnotation((current) => ({ ...current, ...patch }));
  }

  function openTool(tool: 'annotation' | 'versioned' | 'legacy-surface' | 'anatomy' | 'rbl' | 'gingivitis' | 'brar' | 'association' | 'spatial' | 'segmentation' | 'audit') {
    setVersionedMode(tool === 'versioned');
    setLegacySurfaceMode(tool === 'legacy-surface');
    setAnatomicalOverlayMode(tool === 'anatomy');
    setRblPreviewMode(tool === 'rbl');
    setGingivitisPreviewMode(tool === 'gingivitis');
    setBrarPreviewMode(tool === 'brar');
    setAnnotationMode(tool === 'annotation');
    setAssociationMode(tool === 'association');
    setSpatialMode(tool === 'spatial');
    setResultsMode(tool === 'segmentation');
    setStructuralAuditMode(tool === 'audit');
    setValidationMode(false);
  }

  return <><a className="skip-link" href="#workspace-main">Skip to main workspace</a><div className="app-shell annotation-app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">P</div><div><strong>PERIO<span>LAB</span></strong></div></div>
      <ThesisNavigation active={workflow === 'image-review' ? 'individual' : 'testing'} />
      <div className="sidebar-foot"><span className="status-dot" />Local prototype <small>No clinical connection yet</small></div>
    </aside>
    <main className="main-area" id="workspace-main">
      <header className="topbar"><div><span className="breadcrumb">RESEARCH WORKSPACE / STRUCTURAL REVIEW</span><h1>Oral assessment and treatment planning</h1></div><span className="pill neutral">RESEARCH ONLY</span></header>
      <div className="content">
        {!currentImage && workflow === 'image-review' ? <section className="annotation-intake case-library">
          <span className="eyebrow">CASE LIBRARY</span><h2>Individual case review</h2>
          <p>Inspect a versioned library case. For the multi-expert thesis pilot, use Expert validation studies. Individual review records remain separate from study references.</p>
          <div className="review-mode-cards" role="radiogroup" aria-label="Review mode"><button className={intakeReviewMode==='independent_evaluation'?'selected':''} onClick={()=>setIntakeReviewMode('independent_evaluation')}><strong>Independent evaluation</strong><span>Review the source image before any AI result is revealed.</span></button><button className={intakeReviewMode==='ai_assisted'?'selected':''} onClick={()=>setIntakeReviewMode('ai_assisted')}><strong>Routine AI-assisted review</strong><span>Review with versioned AI support and expert correction.</span></button></div>
          <div className="case-library-heading"><div><h3>{intakeReviewMode==='independent_evaluation'?'Independent evaluation cases':'Routine AI-assisted cases'}</h3><span>{caseLibrary.length} cases from the frozen manifest</span></div><label>Partition<select value={caseFilter} onChange={e=>setCaseFilter(e.target.value as typeof caseFilter)}><option>All</option><option>Training</option><option>Validation</option></select></label></div>
          <div className="library-case-grid">{caseLibrary.filter(x=>caseFilter==='All'||x.source_partition===caseFilter).map((entry,i)=><button key={entry.stable_image_id} disabled={!!caseLoading} onClick={()=>void openLibraryCase(entry)}><strong>Case {i+1}</strong><span>{entry.arch} · {entry.site}</span><span>{entry.visible_tooth_count} visible teeth</span><small>{caseLoading===entry.stable_image_id?'Opening…':'Open case'}</small></button>)}</div>
          {error && <div className="save-error" role="alert">{error}</div>}
        </section> : !currentImage ? <section className="annotation-intake exploratory-workflow">
          <span className="eyebrow">EXPLORATORY TOOLS</span><h2>Upload your own images</h2>
          <p>Upload color intraoral photographs for gingivitis screening, periapicals for structural preview, or panoramic radiographs for the BRAR image-level research estimate. Valid images proceed directly to the appropriate model findings. Uploading does not enroll an image in a formal study.</p>
          <label className={`dropzone ${isValidatingUpload ? 'validating' : ''}`} aria-live="polite"><strong>{isValidatingUpload ? 'Uploading and checking image…' : 'Choose exploratory dental images'}</strong><small>{isValidatingUpload ? 'Confirming periapical, panoramic, or intraoral format' : 'Multiple images supported'}</small><input type="file" accept="image/*" multiple disabled={isValidatingUpload} onChange={event => void handleFiles(event.target.files)} /></label>
          {error && <div className="save-error" role="alert">{error}</div>}
        </section> : <>
          <div className="annotation-casebar"><div><span className="eyebrow">CASE {imageIndex + 1} OF {images.length}</span><h2>{currentImage.file.name}</h2><span>{currentImage.width} x {currentImage.height} px · {imageId(currentImage.file)}</span></div>
            <div className={`casebar-actions ${currentImage.source==='upload'?'image-actions':'workspace-tools'}`} role="navigation" aria-label={currentImage.source==='upload'?'Uploaded image actions':'Case tools'}>
              {currentImage.source==='library'?<>
                <label className="secondary-btn upload-more">Add images<input type="file" accept="image/*" multiple onChange={event => void handleFiles(event.target.files)} /></label>
              </>:<>
              <label className="secondary-btn upload-more">Add images<input type="file" accept="image/*" multiple onChange={event => void handleFiles(event.target.files)} /></label>
              </>}
            </div></div>
          {savedMessage && <div className="notice teal"><span>✓</span><p>{savedMessage}</p></div>}
          {error && <div className="save-error" role="alert">{error}</div>}
          {gingivitisPreviewMode ? <GingivitisPreviewPanel imageId={imageId(currentImage.file)} imageSrc={currentImage.src} imageFile={currentImage.file} onBack={() => setGingivitisPreviewMode(false)} /> : brarPreviewMode ? <BrarPreviewPanel imageId={imageId(currentImage.file)} imageFile={currentImage.file} onBack={() => setBrarPreviewMode(false)} /> : rblPreviewMode ? <PerioKptPreviewPanel imageId={imageId(currentImage.file)} imageSrc={currentImage.src} imageFile={currentImage.file} onBack={() => setRblPreviewMode(false)} /> : anatomicalOverlayMode ? <AnatomicalOverlayPanel imageId={imageId(currentImage.file)} imageName={currentImage.file.name} imageSrc={currentImage.src} imageFile={currentImage.file} onBack={() => setAnatomicalOverlayMode(false)} /> : legacySurfaceMode ? <LegacySurfaceRecordsPanel imageId={imageId(currentImage.file)} onBack={() => setLegacySurfaceMode(false)} /> : associationMode ? <AssociationReviewPanel imageId={imageId(currentImage.file)} imageSrc={currentImage.src} onBack={() => setAssociationMode(false)} /> : versionedMode ? <UnifiedExpertWorkflow imageId={imageId(currentImage.file)} imageSrc={currentImage.src} imageFile={currentImage.file} width={currentImage.width} height={currentImage.height} mode={imageReviewModes[imageId(currentImage.file)] || intakeReviewMode} caseLabel={currentLibraryCase ? `${currentLibraryCase.arch} · ${currentLibraryCase.site}` : currentImage.file.name} partition={currentLibraryCase?.source_partition} visibleToothCount={currentLibraryCase?.visible_tooth_count} onState={updateReviewState} onBack={() => setVersionedMode(false)} />
            : spatialMode ? <AnnotationCanvas imageId={imageId(currentImage.file)} imageSrc={currentImage.src} imageFile={currentImage.file} width={currentImage.width} height={currentImage.height} onBack={() => setSpatialMode(false)} />
            : structuralAuditMode ? <StructuralAuditViewer imageId={imageId(currentImage.file)} imageSrc={currentImage.src} onBack={() => setStructuralAuditMode(false)} />
            : resultsMode ? <ResultsPanel imageId={imageId(currentImage.file)} imageName={currentImage.file.name} imageSrc={currentImage.src} imageFile={currentImage.file} annotation={annotation} onBack={() => setResultsMode(false)} />
            : validationMode ? <ExpertValidationPanel imageId={imageId(currentImage.file)} imageName={currentImage.file.name} originalSrc={currentImage.src} annotation={annotation} onChange={updateAnnotation} onEdit={() => setValidationMode(false)} onSaved={(timestamp, status) => { updateAnnotation({ validationStatus: status, validationTimestamp: timestamp, validated: status === 'Validated', savedAt: timestamp }); setSavedMessage(`Validation saved as ${status}. Ground truth remains attributable to expert review.`); setResultsMode(imageReviewModes[imageId(currentImage.file)] === 'ai_assisted' || !!reviewStates[imageId(currentImage.file)]?.revealed); }} />
            : annotationMode ? <ExpertAnnotationPanel imageId={imageId(currentImage.file)} imageName={currentImage.file.name} imageSrc={currentImage.src} annotation={annotation} onChange={updateAnnotation} onSaved={(savedAt) => { updateAnnotation({ savedAt, validationStatus: 'Pending' }); setSavedMessage('Annotation saved to the FastAPI research backend. Preliminary analysis remains separate from ground truth.'); }} onContinue={() => setValidationMode(true)} canPrevious={imageIndex > 0} canNext={imageIndex < images.length - 1} imageIndex={imageIndex} imageCount={images.length} onPrevious={() => selectImage(imageIndex - 1)} onNext={() => selectImage(imageIndex + 1)} />
            : currentImage.source==='upload'?<section className="image-review-preview"><div className="image-review-frame"><img src={currentImage.src} alt={`Uploaded image ${currentImage.file.name}`}/></div><div className="image-review-prompt"><span className="eyebrow">IMAGE READY</span><h2>Test this uploaded image</h2><p>Preview model findings for this image. Uploading does not enroll it in a formal study.</p><button className="primary-action" onClick={() => openTool(currentImage.modality === 'intraoral' ? 'gingivitis' : currentImage.modality === 'panoramic' ? 'brar' : 'rbl')}>Show model findings</button><button className="secondary-btn" onClick={() => { setImages([]); setImageIndex(0); setWorkflow('exploratory'); }}>Return to upload testing</button></div></section>:<ExpertAnnotationPanel imageId={imageId(currentImage.file)} imageName={currentImage.file.name} imageSrc={currentImage.src} annotation={annotation} onChange={updateAnnotation} onSaved={(savedAt) => { updateAnnotation({ savedAt, validationStatus: 'Pending' }); setSavedMessage('Annotation saved to the FastAPI research backend. Preliminary analysis remains separate from ground truth.'); }} onContinue={() => setValidationMode(true)} canPrevious={imageIndex > 0} canNext={imageIndex < images.length - 1} imageIndex={imageIndex} imageCount={images.length} onPrevious={() => selectImage(imageIndex - 1)} onNext={() => selectImage(imageIndex + 1)}/>}
        </>}
      </div>
    </main>
  </div></>;
}
