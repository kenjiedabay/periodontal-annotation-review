import { useEffect, useRef, useState } from 'react';
import './DatasetValidationQueue.css';

const API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8000';
type Review = { record_id?: string; task: string; quality: string; correspondence: string; accuracy: string; completeness: string; decision: string; reasons: string[]; notes: string };
type Entry = { case_id: string; dataset: string; partition: string; sampling: string; flag: string; latest: Review | null };
type Detail = { width: number; height: number; image_hash: string; annotation_hash: string; annotation_note: string; shapes: { kind: string; label: string; points: number[][] }[] };
const blank: Review = { task: 'annotation_review', quality: '', correspondence: '', accuracy: '', completeness: '', decision: 'draft', reasons: [], notes: '' };
const labels: Record<string, string> = { approved: 'Approved', needs_correction: 'Needs correction', uncertain: 'Uncertain', excluded: 'Excluded', draft: 'In progress' };
async function request(path: string, body?: unknown) {
  const response = await fetch(`${API}/api/dataset-validation${path}`, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : data.detail?.map((x: { msg: string }) => x.msg).join('; ') || 'Request failed');
  return data;
}

export default function DatasetValidationQueue({ onExit }: { onExit: () => void }) {
  const [name, setName] = useState(() => localStorage.getItem('dataset-reviewer') || '');
  const [reviewer, setReviewer] = useState('');
  const [entries, setEntries] = useState<Entry[]>([]);
  const [dataset, setDataset] = useState('All');
  const [filter, setFilter] = useState('all');
  const [selected, setSelected] = useState<Entry | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function start() {
    setBusy(true); setError('');
    try { const data = await request(`/queue?reviewer=${encodeURIComponent(name.trim())}`); setEntries(data.entries); setReviewer(name.trim()); localStorage.setItem('dataset-reviewer', name.trim()); }
    catch (e) { setError(String(e)); } finally { setBusy(false); }
  }
  const scope = entries.filter(x => dataset === 'All' || x.dataset === dataset);
  const visible = scope.filter(x => filter === 'all' || (filter === 'pending' ? !x.latest || x.latest.decision === 'draft' : x.latest?.decision === filter));
  const done = scope.filter(x => x.latest && x.latest.decision !== 'draft').length;
  function updated(record: Review, id: string) { setEntries(items => items.map(x => x.case_id === id ? { ...x, latest: record } : x)); }
  function next(id: string) {
    const index = visible.findIndex(x => x.case_id === id);
    const ordered = [...visible.slice(index + 1), ...visible.slice(0, index)];
    setSelected(ordered.find(x => !x.latest || x.latest.decision === 'draft') || null);
  }
  async function download() {
    try {
      const data = await request(`/export?reviewer=${encodeURIComponent(reviewer)}`);
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
      const a = document.createElement('a'); a.href = url; a.download = `dataset-review-${reviewer}.json`; a.click(); URL.revokeObjectURL(url);
    } catch (e) { setError(String(e)); }
  }
  return <main className="dv-shell">
    <header className="dv-header"><div><span className="eyebrow">EXPERT WORKSPACE</span><h1>Dataset validation</h1><p>One case. A short checklist. A traceable decision.</p></div>{!selected && <button onClick={onExit}>Back to workspace</button>}</header>
    {error && <p className="dv-error" role="alert">{error}</p>}
    {!reviewer ? <section className="dv-welcome"><h2>Start or resume your review</h2><p>Use the same anonymous reviewer ID to return to your saved cases.</p><label>Reviewer ID<input value={name} onChange={e => setName(e.target.value)} placeholder="e.g. expert-01" onKeyDown={e => { if (e.key === 'Enter') void start(); }} /></label><button className="dv-primary" disabled={busy || !/^[A-Za-z0-9_-]{2,64}$/.test(name.trim())} onClick={() => void start()}>{busy ? 'Loading queue…' : 'Open my queue'}</button><p>Review existing dataset annotations. Independent reference annotation remains a separate workflow in the main workspace.</p></section>
      : selected ? <CaseReview key={`${reviewer}:${selected.case_id}`} entry={selected} reviewer={reviewer} onSaved={r => updated(r, selected.case_id)} onBack={() => setSelected(null)} onNext={() => next(selected.case_id)} />
      : <>
        <section className="dv-summary"><div><strong>{done} / {scope.length}</strong><span>cases with a saved decision</span><progress value={done} max={scope.length || 1} /></div><div><strong>{reviewer}</strong><span>Anonymous reviewer</span></div><button onClick={() => void download()}>Export review records</button><button onClick={() => setReviewer('')}>Switch reviewer</button></section>
        <div className="dv-toolbar"><label>Dataset<select aria-label="Dataset" value={dataset} onChange={e => setDataset(e.target.value)}><option>All</option><option>DenPAR</option><option>Gingivitis</option></select></label><label>Show<select aria-label="Show" value={filter} onChange={e => setFilter(e.target.value)}><option value="all">All cases</option><option value="pending">Pending / in progress</option>{Object.entries(labels).filter(([k]) => k !== 'draft').map(([k, v]) => <option value={k} key={k}>{v}</option>)}</select></label><button className="dv-primary" disabled={!visible.some(x => !x.latest || x.latest.decision === 'draft')} onClick={() => setSelected(visible.find(x => !x.latest || x.latest.decision === 'draft') || null)}>Resume next pending case</button></div>
        <p className="dv-note">DenPAR is a targeted pilot; Gingivitis is a development inventory. These queues are not representative validation samples. Patient independence remains unverified.</p>
        <div className="dv-cases">{visible.map((x, i) => <button key={x.case_id} onClick={() => setSelected(x)}><span className="dv-case-number">{i + 1}</span><div><strong>{x.case_id}</strong><small>{x.dataset} · {x.partition} · {x.sampling}</small></div><span className={`dv-badge ${x.latest?.decision || ''}`}>{x.latest ? labels[x.latest.decision] : 'Not started'}</span></button>)}</div>{!visible.length && <p>No cases match this filter.</p>}
      </>}
  </main>;
}

function CaseReview({ entry, reviewer, onSaved, onBack, onNext }: { entry: Entry; reviewer: string; onSaved: (r: Review) => void; onBack: () => void; onNext: () => void }) {
  const [detail, setDetail] = useState<Detail | null>(null);
  const [form, setForm] = useState<Review>(entry.latest || { ...blank });
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [status, setStatus] = useState(entry.latest ? 'Saved review loaded' : 'Not started');
  const [overlay, setOverlay] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [loaded, setLoaded] = useState(false);
  const [undo, setUndo] = useState<Review[]>([]);
  const parent = useRef(entry.latest?.record_id || null);
  const saving = useRef(false);
  useEffect(() => { let active = true; request(`/cases/${entry.case_id}`).then(x => { if (active) setDetail(x); }).catch(e => { if (active) setError(String(e)); }); return () => { active = false; }; }, [entry.case_id]);
  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => { if (dirty || saving.current) { e.preventDefault(); e.returnValue = ''; } };
    window.addEventListener('beforeunload', handler); return () => window.removeEventListener('beforeunload', handler);
  }, [dirty]);
  async function save(decision = 'draft') {
    if (!detail || saving.current || !loaded) return false;
    saving.current = true; setBusy(true); setError(''); setStatus('Saving…');
    try {
      const { record_id: _id, ...values } = form;
      // Only editable fields are sent; persisted records also contain audit metadata.
      const payload = Object.fromEntries(Object.keys(blank).map(k => [k, values[k as keyof typeof values]]));
      const record = await request(`/cases/${entry.case_id}/reviews`, { ...payload, decision, reviewer, parent_id: parent.current, image_hash: detail.image_hash, annotation_hash: detail.annotation_hash });
      parent.current = record.record_id; setForm(Object.fromEntries([...Object.keys(blank), 'record_id'].map(k => [k, record[k]])) as Review); setDirty(false); onSaved(record); setStatus(decision === 'draft' ? 'Draft saved' : `${labels[decision]} · saved`); return true;
    } catch (e) { setError(String(e)); setStatus('Not saved — retry before leaving'); return false; }
    finally { saving.current = false; setBusy(false); }
  }
  useEffect(() => { if (!dirty || busy || !detail || !loaded || error) return; const timer = window.setTimeout(() => { void save(); }, 1200); return () => window.clearTimeout(timer); });
  function change(patch: Partial<Review>) { setUndo(items => [...items.slice(-19), form]); setForm(x => ({ ...x, ...patch, decision: 'draft' })); setDirty(true); setError(''); setStatus('Unsaved changes'); }
  async function leave(action: () => void) { if (!dirty || await save()) action(); }
  const canApprove = form.quality === 'suitable' && (form.task === 'image_suitability' || (form.correspondence === 'correct' && form.accuracy === 'acceptable' && form.completeness === 'complete'));
  const imageUrl = `${API}/api/dataset-validation/cases/${entry.case_id}/image`;
  return <>
    <div className="dv-toolbar"><button disabled={busy} onClick={() => void leave(onBack)}>← Queue</button><div><strong>{entry.case_id}</strong><small>{entry.dataset} · {entry.partition} · {reviewer}</small></div><span role="status">{status}</span><button disabled={busy || !dirty || !loaded} onClick={() => void save()}>Save draft</button><button disabled={busy} onClick={() => void leave(onNext)}>Next pending →</button></div>
    {error && <p className="dv-error" role="alert">{error}</p>}
    <div className="dv-review">
      <section className="dv-image-panel"><div className="dv-toolbar"><button onClick={() => setOverlay(x => !x)} aria-pressed={overlay}>{overlay ? 'Hide' : 'Show'} annotations</button><button aria-label="Zoom out" onClick={() => setZoom(x => Math.max(.5, x - .25))}>−</button><span>{Math.round(zoom * 100)}%</span><button aria-label="Zoom in" onClick={() => setZoom(x => Math.min(4, x + .25))}>+</button><button onClick={() => setZoom(1)}>Fit</button></div>
        <div className="dv-image-scroll">{detail && <svg role="img" aria-label="Original image with optional source annotations" viewBox={`0 0 ${detail.width} ${detail.height}`} style={{ width: `${zoom * 100}%`, minWidth: `${zoom * 100}%`, height: `${zoom * 100}%`, minHeight: `${zoom * 100}%` }}>
          <image href={imageUrl} width={detail.width} height={detail.height} onLoad={() => setLoaded(true)} onError={() => { setLoaded(false); setError('Image could not load. Reload this case before reviewing.'); }} />
          {overlay && detail.shapes.map((s, i) => <g key={i} fill="none" stroke={s.kind === 'point' ? '#55e6ff' : '#ffcc66'} strokeWidth={Math.max(detail.width / 400, 2)}><title>{s.label}</title>{s.kind === 'point' ? <circle cx={s.points[0][0]} cy={s.points[0][1]} r={detail.width / 140} /> : s.kind === 'line' ? <polyline points={s.points.map(p => p.join(',')).join(' ')} /> : <><rect x={s.points[0][0]} y={s.points[0][1]} width={s.points[1][0]} height={s.points[1][1]} /><text x={s.points[0][0]} y={Math.max(18, s.points[0][1] - 5)} fill="#ffcc66" stroke="none" fontSize={detail.width / 55}>{s.label}</text></>}</g>)}
        </svg>}{!detail && <p>Loading original image and annotations…</p>}</div>
        <p className="dv-note">{detail?.annotation_note}.</p><p className="dv-note">Zoom, then scroll to inspect details. Source files are preserved.</p>
      </section>
      <fieldset className="dv-checklist" disabled={busy || !detail || !loaded}><legend>Review checklist</legend>
        <Choice label="What are you validating?" value={form.task} options={[['annotation_review', 'Image and existing annotations'], ['image_suitability', 'Image suitability only']]} onChange={task => change({ task })} />
        <Choice label="1. Is the image suitable for this task?" value={form.quality} options={[['suitable', 'Yes'], ['limited', 'Limited'], ['unusable', 'Unusable']]} onChange={quality => change({ quality })} />
        {form.task === 'annotation_review' && <><Choice label="2. Are annotations on the correct regions?" value={form.correspondence} options={[['correct', 'Correct'], ['incorrect', 'Incorrect'], ['uncertain', 'Uncertain']]} onChange={correspondence => change({ correspondence })} /><Choice label="3. Are the annotations accurate?" value={form.accuracy} options={[['acceptable', 'Acceptable'], ['correction_needed', 'Need correction'], ['cannot_assess', 'Cannot assess']]} onChange={accuracy => change({ accuracy })} /><Choice label="4. Are required annotations complete?" value={form.completeness} options={[['complete', 'Complete'], ['missing', 'Missing annotations'], ['cannot_assess', 'Cannot assess']]} onChange={completeness => change({ completeness })} /></>}
        <label>Reason <small>Required for decisions other than approve; a note also works.</small><select value="" onChange={e => { if (e.target.value && !form.reasons.includes(e.target.value)) change({ reasons: [...form.reasons, e.target.value] }); }}><option value="">Add a reason…</option>{[['blur', 'Blur'], ['cropped_anatomy', 'Cropped anatomy'], ['wrong_region', 'Wrong region'], ['missing_annotation', 'Missing annotation'], ['inaccurate_annotation', 'Inaccurate annotation'], ['unclear_label', 'Unclear label'], ['other', 'Other']].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></label>
        <div className="dv-reasons">{form.reasons.map(reason => <button key={reason} onClick={() => change({ reasons: form.reasons.filter(x => x !== reason) })}>{reason.replace(/_/g, ' ')} ×</button>)}</div>
        <label>Notes (optional)<textarea value={form.notes} maxLength={4000} rows={3} onChange={e => change({ notes: e.target.value })} placeholder="Describe the region or correction needed." /></label>
        <button disabled={!undo.length} onClick={() => { setForm({ ...undo[undo.length - 1], decision: 'draft' }); setUndo(x => x.slice(0, -1)); setDirty(true); setError(''); }}>Undo last change</button>
        <div className="dv-decisions">{Object.entries(labels).filter(([k]) => k !== 'draft').map(([decision, label]) => <button key={decision} className={decision === 'approved' ? 'dv-primary' : ''} disabled={decision === 'approved' ? !canApprove : !form.quality || (!form.reasons.length && !form.notes.trim())} onClick={() => void save(decision)}>{label}</button>)}</div>
        <p className="dv-note">Decisions apply to this case and task only. “Needs correction” sends the case to a follow-up queue; it does not alter source annotations.</p>
      </fieldset>
    </div>
  </>;
}

function Choice({ label, value, options, onChange }: { label: string; value: string; options: string[][]; onChange: (value: string) => void }) {
  return <label>{label}<select value={value} onChange={e => onChange(e.target.value)}><option value="" disabled>Choose…</option>{options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></label>;
}
