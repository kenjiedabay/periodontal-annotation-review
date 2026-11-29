import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { CORRECTION_API, blankClinical, correctionRequest, decisionName, labelName, type Batch, type BatchEntry, type CaseData, type CorrectionForm, type Mark, type Point, type SavedCorrection } from '../lib/expertCorrection';
import ClinicalEvidenceForm from './ClinicalEvidenceForm';
import './DatasetValidationQueue.css';
import './ExpertCorrectionWorkspace.css';

export default function ExpertCorrectionWorkspace({ onExit, onInventory }: { onExit: () => void; onInventory: () => void }) {
  const [name, setName] = useState(() => localStorage.getItem('dataset-reviewer') || '');
  const [reviewer, setReviewer] = useState('');
  const [batch, setBatch] = useState<Batch | null>(null);
  const [active, setActive] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  async function start() {
    setBusy(true); setError('');
    try { const id = name.trim(); const data = await correctionRequest(`/batch?reviewer=${encodeURIComponent(id)}`); setBatch(data); setReviewer(id); localStorage.setItem('dataset-reviewer', id); }
    catch (e) { setError(String(e)); } finally { setBusy(false); }
  }
  const entries = batch?.entries || [];
  const approved = entries.filter(x => x.latest?.decision === 'approved').length;
  const completed = entries.filter(x => x.latest && x.latest.decision !== 'draft').length;
  const pending = (x: BatchEntry) => !x.latest || x.latest.decision === 'draft';
  function saved(record: SavedCorrection, id: string) { setBatch(current => current ? { ...current, entries: current.entries.map(x => x.case_id === id ? { ...x, latest: record } : x) } : current); }
  function next() {
    const index = entries.findIndex(x => x.case_id === active);
    const remaining = [...entries.slice(index + 1), ...entries.slice(0, index)];
    const found = remaining.find(pending); setActive(found?.case_id || null);
    if (!found) setNotice('No other pending cases in this batch. Revisit any case below or export approved corrections.');
  }
  async function download() {
    setBusy(true); setError('');
    try {
      const response = await fetch(`${CORRECTION_API}/api/expert-correction/export?reviewer=${encodeURIComponent(reviewer)}`);
      if (!response.ok) throw new Error((await response.json()).detail || 'Export failed');
      const url = URL.createObjectURL(await response.blob()); const link = document.createElement('a'); link.href = url; link.download = `expert-corrections-${reviewer}.zip`; link.click(); URL.revokeObjectURL(url);
      setNotice('Exported approved structural annotations, source comparisons and a separate clinical-evidence file. No training started.');
    } catch (e) { setError(String(e)); } finally { setBusy(false); }
  }
  return <main className="dv-shell ec-shell"><header className="dv-header"><div><span className="eyebrow">EXPERT CORRECTION · 10-CASE STARTER BATCH</span><h1>Dataset annotation review</h1><p>Review, correct and approve existing structural annotations. Corrections remain separate from blinded study references.</p></div>{!active && <button onClick={onExit}>Back to workspace</button>}</header>
    {error && <p className="dv-error" role="alert">{error}</p>}
    {!reviewer ? <section className="dv-welcome"><h2>Start with ten cases</h2><p>Review DenPAR landmarks and bone lines, correct their placement, and confirm tooth correspondence. Your progress is saved under your reviewer ID.</p><label>Reviewer ID<input value={name} placeholder="e.g. expert-01" onChange={e => setName(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && /^[A-Za-z0-9_-]{2,64}$/.test(name.trim())) void start(); }} /></label><button className="dv-primary" disabled={busy || !/^[A-Za-z0-9_-]{2,64}$/.test(name.trim())} onClick={() => void start()}>{busy ? 'Loading…' : 'Open my 10 cases'}</button><p className="dv-note">This is assisted correction of training images. Independent evaluation is a separate workflow.</p></section>
      : active ? <CorrectionCase key={`${reviewer}:${active}`} caseId={active} reviewer={reviewer} position={entries.findIndex(x => x.case_id === active) + 1} total={entries.length} onSaved={r => saved(r, active)} onBack={() => setActive(null)} onNext={next} />
      : <><section className="dv-summary"><div><strong>{completed} / {entries.length}</strong><span>cases with a decision · {approved} approved</span><progress value={completed} max={entries.length || 1} /></div><div><strong>{reviewer}</strong><span>Anonymous expert</span></div><button className="dv-primary" disabled={!entries.some(pending)} onClick={() => setActive(entries.find(pending)?.case_id || null)}>Resume next case</button><button disabled={busy || !approved} onClick={() => void download()}>Export approved corrections</button></section>
        {notice && <p className="ec-notice" role="status">{notice}</p>}
        <div className="ec-targets"><article><span>Structural annotations</span><strong>{approved ? `${approved} approved cases` : 'Ready for expert review'}</strong><small>Corrected landmarks and bone lines</small></article><article><span>Disease & clinical severity</span><strong>Clinical evidence needed</strong><small>Verified diagnosis and examination records</small></article><article><span>Progression prediction</span><strong>Follow-up evidence needed</strong><small>Verified dated outcomes for the same patient/site</small></article></div>
        <h2>Your starter batch</h2><p className="dv-note">Ten frozen Training cases for workflow calibration. This is not a representative accuracy study.</p><div className="dv-cases">{entries.map((x, i) => <button key={x.case_id} onClick={() => setActive(x.case_id)}><span className="dv-case-number">{i + 1}</span><div><strong>Case {i + 1} of {entries.length}</strong><small>{x.case_id} · Training</small></div><span className={`dv-badge ${x.latest?.decision || ''}`}>{decisionName(x.latest?.decision)}</span></button>)}</div>
        <details className="ec-researcher"><summary>Researcher tools and full inventory</summary><p>The full dataset checklist is separate from this correction batch. Exported corrections require a training and evaluation plan before model updates.</p><button onClick={onInventory}>Open full dataset inventory</button><button onClick={() => { setReviewer(''); setBatch(null); }}>Switch reviewer</button></details>
      </>}
  </main>;
}

function CorrectionCase({ caseId, reviewer, position, total, onSaved, onBack, onNext }: { caseId: string; reviewer: string; position: number; total: number; onSaved: (r: SavedCorrection) => void; onBack: () => void; onNext: () => void }) {
  const [data, setData] = useState<CaseData | null>(null);
  const [form, setForm] = useState<CorrectionForm>({ annotations: [], quality: 'not_assessed', decision: 'draft', notes: '', clinical: blankClinical() });
  const [selected, setSelected] = useState('');
  const [step, setStep] = useState<'review' | 'correct' | 'approve'>('review');
  const [zoom, setZoom] = useState(1);
  const [showSource, setShowSource] = useState(false);
  const [showEdits, setShowEdits] = useState(true);
  const [loaded, setLoaded] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [status, setStatus] = useState('Loading case…');
  const [undo, setUndo] = useState<CorrectionForm[]>([]);
  const [drawing, setDrawing] = useState<{ label: Mark['label']; points: Point[] } | null>(null);
  const [dragging, setDragging] = useState(false);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ id: string; index: number } | null>(null);
  const formRef = useRef(form);
  const parent = useRef<string | null>(null);
  const saving = useRef(false);
  useEffect(() => {
    let live = true;
    correctionRequest(`/cases/${caseId}?reviewer=${encodeURIComponent(reviewer)}`).then((result: CaseData) => {
      if (!live) return;
      const record = result.latest;
      const initial = record ? { annotations: record.annotations, quality: record.quality, decision: record.decision, notes: record.notes, clinical: record.clinical } : { annotations: result.source.annotations, quality: 'not_assessed', decision: 'draft', notes: '', clinical: blankClinical() };
      setData(result); setForm(initial); formRef.current = initial; parent.current = record?.record_id || null; setSelected(initial.annotations[0]?.annotation_id || ''); setStatus(record ? `${decisionName(record.decision)} · saved version loaded` : 'Ready for review');
    }).catch(e => { if (live) { setError(String(e)); setStatus('Case unavailable'); } });
    return () => { live = false; };
  }, [caseId, reviewer]);
  useEffect(() => {
    const handler = (event: BeforeUnloadEvent) => { if (dirty || saving.current || drawing) { event.preventDefault(); event.returnValue = ''; } };
    window.addEventListener('beforeunload', handler); return () => window.removeEventListener('beforeunload', handler);
  }, [dirty, drawing]);
  function update(next: CorrectionForm, remember = true) {
    if (saving.current) return;
    const previousForm = formRef.current;
    if (remember) setUndo(previous => [...previous.slice(-24), previousForm]);
    const value = { ...next, decision: 'draft' }; formRef.current = value; setForm(value); setDirty(true); setError(''); setStatus('Unsaved changes');
  }
  function edit(id: string, patch: Partial<Mark>, remember = true) { update({ ...formRef.current, annotations: formRef.current.annotations.map(x => x.annotation_id === id ? { ...x, reviewed: false, ...patch } : x) }, remember); }
  async function save(decision = 'draft') {
    if (!data || !loaded || saving.current || drawing || drag.current) return false;
    saving.current = true; setBusy(true); setError(''); setStatus('Saving…');
    try {
      const current = formRef.current;
      const record: SavedCorrection = await correctionRequest(`/cases/${caseId}/records`, { ...current, decision, reviewer, parent_id: parent.current, image_hash: data.source.image_hash, annotation_hash: data.source.annotation_hash });
      parent.current = record.record_id;
      const next = { ...current, decision: record.decision }; formRef.current = next; setForm(next); setDirty(false); setData(d => d ? { ...d, latest: record, version_count: d.version_count + 1 } : d); onSaved(record); setStatus(decision === 'draft' ? 'Draft saved' : `${decisionName(decision)} · saved`); return true;
    } catch (e) { setError(String(e)); setStatus('Not saved — check the message and retry'); return false; }
    finally { saving.current = false; setBusy(false); }
  }
  useEffect(() => {
    if (!dirty || !loaded || busy || drawing || dragging || error) return;
    const timer = window.setTimeout(() => { void save(); }, 1500); return () => window.clearTimeout(timer);
  }, [form, dirty, loaded, busy, drawing, dragging, error]);
  async function leave(action: () => void) { if (drawing) { setError('Finish or cancel the annotation you are drawing before leaving.'); return; } if (!dirty || await save()) action(); }
  const mark = form.annotations.find(x => x.annotation_id === selected);
  const checked = form.annotations.filter(x => x.reviewed).length;
  const canConfirm = !!mark && (mark.state === 'visible' ? mark.tooth_ids.length === (mark.surface === 'interproximal' ? 2 : 1) && new Set(mark.tooth_ids).size === mark.tooth_ids.length && mark.tooth_ids.every(x => /^[1-4][1-8]$/.test(x)) && mark.surface !== 'unassigned' : !!mark.note.trim());
  const canApprove = form.quality === 'suitable' && form.annotations.some(x => x.state === 'visible') && form.annotations.every(x => x.reviewed && x.state !== 'uncertain');
  function point(event: { clientX: number; clientY: number }): Point | null {
    if (!svg.current || !data) return null;
    const matrix = svg.current.getScreenCTM(); if (!matrix) return null;
    const p = svg.current.createSVGPoint(); p.x = event.clientX; p.y = event.clientY;
    const original = p.matrixTransform(matrix.inverse());
    if (original.x < 0 || original.y < 0 || original.x >= data.source.width || original.y >= data.source.height) return null;
    return [Math.round(original.x * 100) / 100, Math.round(original.y * 100) / 100];
  }
  function addMark(label: Mark['label'], points: Point[]) {
    const id = `expert-${crypto.randomUUID()}`;
    update({ ...formRef.current, annotations: [...formRef.current.annotations, { annotation_id: id, label, state: 'visible', points, tooth_ids: [], surface: 'unassigned', reviewed: false, note: '' }] });
    setSelected(id); setDrawing(null);
  }
  function canvasClick(event: ReactPointerEvent<SVGSVGElement>) {
    if (!drawing || saving.current || !loaded) return;
    const p = point(event); if (!p) return;
    if (drawing.label === 'bone_line') setDrawing({ ...drawing, points: [...drawing.points, p] }); else addMark(drawing.label, [p]);
  }
  function beginDrag(event: ReactPointerEvent<SVGCircleElement>, id: string, index: number) {
    event.stopPropagation(); if (step !== 'correct' || saving.current || drawing || !loaded) return;
    const previousForm = formRef.current;
    setSelected(id); setUndo(history => [...history.slice(-24), previousForm]); drag.current = { id, index }; setDragging(true); svg.current?.setPointerCapture(event.pointerId);
  }
  function move(event: ReactPointerEvent<SVGSVGElement>) {
    if (!drag.current || saving.current) return;
    const p = point(event); if (!p) return;
    const { id, index } = drag.current; const item = formRef.current.annotations.find(x => x.annotation_id === id);
    if (item) edit(id, { points: item.points.map((old, i) => i === index ? p : old) }, false);
  }
  function endDrag(event: ReactPointerEvent<SVGSVGElement>) { if (svg.current?.hasPointerCapture(event.pointerId)) svg.current.releasePointerCapture(event.pointerId); drag.current = null; setDragging(false); }
  function changeState(state: Mark['state']) {
    if (!mark) return;
    const original = data?.source.annotations.find(x => x.annotation_id === mark.annotation_id);
    if (state === 'visible' && !mark.points.length && !original) { setError('Use Undo to restore this added annotation, or keep it rejected and add a new one.'); return; }
    edit(mark.annotation_id, { state, points: state === 'visible' ? mark.points.length ? mark.points : original!.points : [] });
  }
  const dimensions = data?.source;
  return <>
    <div className="dv-toolbar ec-case-toolbar"><button disabled={busy} onClick={() => void leave(onBack)}>Save & return to batch</button><div><strong>Case {position} of {total}</strong><small>{caseId} · Training · {reviewer}</small></div><span role="status">{status}</span><button disabled={busy || !dirty || !!drawing || !loaded} onClick={() => void save()}>Save draft</button><button disabled={busy} onClick={() => void leave(onNext)}>Next pending case →</button></div>
    <nav className="ec-steps" aria-label="Correction steps">{(['review', 'correct', 'approve'] as const).map((s, i) => <button key={s} className={step === s ? 'active' : ''} disabled={busy || !!drawing} onClick={() => setStep(s)}><b>{i + 1}</b>{s === 'review' ? 'Review image' : s === 'correct' ? 'Correct annotations' : 'Approve & export'}</button>)}</nav>
    {error && <p className="dv-error" role="alert">{error}</p>}
    <div className="dv-review ec-review">
      <section className="dv-image-panel"><div className="dv-toolbar ec-image-tools"><button disabled={!!drawing} aria-pressed={showEdits} onClick={() => setShowEdits(x => !x)}>{showEdits ? 'Hide corrections' : 'Show corrections'}</button><button aria-pressed={showSource} onClick={() => setShowSource(x => !x)}>{showSource ? 'Hide source' : 'Compare source'}</button><button aria-label="Zoom out" onClick={() => setZoom(x => Math.max(.5, x - .25))}>−</button><button aria-label="Zoom in" onClick={() => setZoom(x => Math.min(4, x + .25))}>+</button><button onClick={() => setZoom(1)}>Fit</button><span>{Math.round(zoom * 100)}%</span></div>
        <div className="dv-image-scroll ec-canvas">{dimensions && <svg ref={svg} role="img" aria-label="Editable radiograph" viewBox={`0 0 ${dimensions.width} ${dimensions.height}`} style={{ width: `${zoom * 100}%`, minWidth: `${zoom * 100}%`, height: `${zoom * 100}%`, minHeight: `${zoom * 100}%`, touchAction: step === 'correct' ? 'none' : 'auto', cursor: drawing ? 'crosshair' : 'default' }} onPointerDown={canvasClick} onPointerMove={move} onPointerUp={endDrag} onPointerCancel={endDrag}>
          <image href={`${CORRECTION_API}/api/dataset-validation/cases/${caseId}/image`} width={dimensions.width} height={dimensions.height} onLoad={() => setLoaded(true)} onError={() => { setLoaded(false); setError('The original image could not load. Return to the batch and reopen this case.'); }} />
          {showSource && data.source.annotations.map(item => <Geometry key={`source-${item.annotation_id}`} mark={item} color="#e3e8ed" dashed radius={dimensions.width / 155} />)}
          {showEdits && form.annotations.filter(x => x.state === 'visible').map(item => <g key={item.annotation_id} data-annotation-id={item.annotation_id} onPointerDown={e => { if (!drawing) { e.stopPropagation(); setSelected(item.annotation_id); } }}><Geometry mark={item} color={item.annotation_id === selected ? '#ffffff' : item.reviewed ? '#46e2b8' : '#ffca6c'} radius={dimensions.width / 155} />{step === 'correct' && item.annotation_id === selected && item.points.map((p, i) => <circle key={i} data-vertex={i} cx={p[0]} cy={p[1]} r={dimensions.width / 100} fill="#087c79" stroke="white" strokeWidth={dimensions.width / 450} style={{ cursor: 'grab' }} onPointerDown={e => beginDrag(e, item.annotation_id, i)} />)}</g>)}
          {drawing?.points.length ? <polyline points={drawing.points.map(p => p.join(',')).join(' ')} fill="none" stroke="#46e2b8" strokeWidth={dimensions.width / 300} pointerEvents="none" /> : null}
        </svg>}{!dimensions && <p>Loading source and saved corrections…</p>}</div>
        <div className="ec-legend"><span>● Selected</span><span>● To review</span><span>● Confirmed</span><span>┄ Source proposal</span></div>
        <p className="dv-note">{drawing ? drawing.label === 'bone_line' ? 'Click along the crest, then finish the line.' : `Click to place the ${labelName(drawing.label)}.` : step === 'correct' ? 'Select an annotation, then drag its handles. Coordinates follow the original image at any zoom.' : 'Inspect the original image and toggle the overlays. Scroll to pan when zoomed.'}</p>
        {drawing && <div className="dv-toolbar"><button disabled={drawing.label !== 'bone_line' || drawing.points.length < 2} onClick={() => addMark(drawing.label, drawing.points)}>Finish bone line</button><button onClick={() => setDrawing(null)}>Cancel drawing</button></div>}
      </section>
      <fieldset className="dv-checklist ec-checklist" disabled={busy || !loaded || !data}><legend>{step === 'review' ? '1. Review the image' : step === 'correct' ? '2. Correct and confirm' : '3. Final decision'}</legend>
        {step === 'review' && <><p>This batch contains existing structural proposals. Confirm each feature yourself; the source is not an independent reference.</p><label>Image suitability<select value={form.quality} onChange={e => update({ ...form, quality: e.target.value })}><option value="not_assessed">Choose…</option><option value="suitable">Suitable for structural annotation</option><option value="limited">Limited visibility</option><option value="unusable">Unusable</option></select></label><div className="ec-progress"><strong>{checked} / {form.annotations.length} annotations confirmed</strong><progress value={checked} max={form.annotations.length || 1} /></div><p>Check the CEJ, root apex and bone lines. For each visible annotation, record its FDI tooth number and anatomical surface. Keep missing or unclear structures explicit.</p><button className="dv-primary" onClick={() => setStep('correct')}>Start correcting</button><button onClick={() => setStep('approve')}>Image cannot be assessed</button></>}
        {step === 'correct' && <><div className="ec-progress"><strong>{checked} / {form.annotations.length} confirmed</strong><progress value={checked} max={form.annotations.length || 1} /></div><label>Annotation<select aria-label="Annotation" value={selected} disabled={!!drawing} onChange={e => setSelected(e.target.value)}>{form.annotations.map((item, i) => <option key={item.annotation_id} value={item.annotation_id}>{i + 1}. {labelName(item.label)} · {item.tooth_ids.join('/') || 'Tooth unassigned'} · {item.reviewed ? 'confirmed' : item.state}</option>)}</select></label>
          {mark && <><label>Visibility / disposition<select aria-label="Visibility / disposition" value={mark.state} disabled={!!drawing} onChange={e => changeState(e.target.value as Mark['state'])}><option value="visible">Visible</option><option value="not_visible">Not visible</option><option value="uncertain">Uncertain</option><option value="not_applicable">Not applicable</option><option value="rejected">Reject source annotation</option></select></label>
            <ToothField key={mark.annotation_id} value={mark.tooth_ids} onChange={tooth_ids => edit(mark.annotation_id, { tooth_ids })} />
            <label>Surface / scope<select aria-label="Surface / scope" value={mark.surface} onChange={e => edit(mark.annotation_id, { surface: e.target.value })}><option value="unassigned">Choose…</option><option value="mesial">Mesial</option><option value="distal">Distal</option><option value="whole_tooth">Whole tooth / root reference</option>{mark.label === 'bone_line' && <option value="interproximal">Interproximal region</option>}</select></label>
            <label>Annotation note<textarea value={mark.note} rows={2} onChange={e => edit(mark.annotation_id, { note: e.target.value })} placeholder="Required for non-visible, uncertain or rejected annotations." /></label>
            <button className="dv-primary" disabled={!canConfirm || !!drawing} onClick={() => { edit(mark.annotation_id, { reviewed: true }); const index = form.annotations.findIndex(x => x.annotation_id === selected); const next = [...form.annotations.slice(index + 1), ...form.annotations.slice(0, index)].find(x => !x.reviewed); if (next) setSelected(next.annotation_id); }}>Confirm annotation & next</button></>}
          <div className="ec-add"><span>Add a missing annotation</span><div>{(['cej', 'apex', 'bone_crest', 'bone_line'] as const).map(label => <button key={label} disabled={!!drawing} onClick={() => { setShowEdits(true); setDrawing({ label, points: [] }); }}>{labelName(label)}</button>)}</div></div>
          <button disabled={!undo.length || !!drawing} onClick={() => { const previous = undo[undo.length - 1]; setUndo(x => x.slice(0, -1)); update(previous, false); if (!previous.annotations.some(x => x.annotation_id === selected)) setSelected(previous.annotations[0]?.annotation_id || ''); }}>Undo last edit</button><button disabled={!!drawing} onClick={() => setStep('approve')}>Review final decision</button>
        </>}
        {step === 'approve' && <><div className="ec-progress"><strong>{checked} / {form.annotations.length} annotations confirmed</strong><span>{form.annotations.filter(x => x.state === 'uncertain').length} uncertain · {form.annotations.filter(x => x.state === 'rejected').length} rejected</span></div><p>Approval applies to this structural annotation set. It does not approve disease, stage or progression labels.</p><label>Case notes<textarea rows={3} value={form.notes} onChange={e => update({ ...form, notes: e.target.value })} placeholder="Required when requesting another review or excluding the case." /></label>
          <ClinicalEvidenceForm value={form.clinical} onChange={clinical => update({ ...formRef.current, clinical })} />
          <div className="dv-decisions"><button className="dv-primary" disabled={!canApprove} onClick={() => void save('approved')}>Approve corrected annotations</button><button disabled={!form.notes.trim()} onClick={() => void save('needs_second_review')}>Needs second review</button><button disabled={!form.notes.trim()} onClick={() => void save('excluded')}>Exclude case</button><button onClick={() => setStep('correct')}>Return to corrections</button></div>
          {!canApprove && <small>To approve: select a suitable image, confirm all annotations and resolve uncertain items. Non-visible structures can remain explicitly marked.</small>}
          {data?.latest && <details><summary>Saved source comparison and evidence status</summary><p className="dv-note">These are changes from the source proposal, not model accuracy measurements.</p><p>{data.latest.comparison.items.filter(x => x.change === 'edited').length} edited · {data.latest.comparison.items.filter(x => x.change === 'added').length} added</p><p>Clinical diagnosis: {data.latest.clinical_evidence_status.diagnosis}<br />Clinical severity: {data.latest.clinical_evidence_status.severity}<br />Progression forecast: {data.latest.clinical_evidence_status.progression_forecast}</p>{data.latest.clinical_evidence_status.longitudinal_pairs.map((pair, i) => <p key={i}>Tooth {pair.tooth_fdi}/{pair.site}: entered CAL change {pair.cal_change_mm} mm over {pair.interval_days} days — unverified observed change.</p>)}</details>}
        </>}
      </fieldset>
    </div>
  </>;
}

function Geometry({ mark, color, dashed = false, radius }: { mark: Mark; color: string; dashed?: boolean; radius: number }) {
  return <g fill="none" stroke={color} strokeWidth={Math.max(radius / 3, 1.5)} strokeDasharray={dashed ? `${radius} ${radius / 2}` : undefined} pointerEvents={dashed ? 'none' : undefined}><title>{labelName(mark.label)} · {mark.tooth_ids.join(', ') || 'Tooth unassigned'}</title>{mark.label === 'bone_line' ? <polyline points={mark.points.map(p => p.join(',')).join(' ')} /> : mark.points[0] && <circle cx={mark.points[0][0]} cy={mark.points[0][1]} r={radius} />}</g>;
}

function ToothField({ value, onChange }: { value: string[]; onChange: (value: string[]) => void }) {
  const [text, setText] = useState(value.join(', '));
  const valueKey = value.join(',');
  useEffect(() => { setText(current => current.split(/[,\s]+/).filter(Boolean).join(',') === valueKey ? current : value.join(', ')); }, [valueKey]);
  return <label>Tooth FDI number(s)<input aria-label="Tooth FDI number(s)" value={text} onChange={e => { setText(e.target.value); const parsed = e.target.value.split(/[,\s]+/).filter(Boolean); if (parsed.join(',') !== valueKey) onChange(parsed); }} placeholder="e.g. 11, or 11, 12 for an interproximal line" /><small>Use patient-based FDI identity, not screen position.</small></label>;
}
