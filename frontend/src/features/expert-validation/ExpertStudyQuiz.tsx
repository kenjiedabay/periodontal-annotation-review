import { useEffect, useState } from 'react';
import ExpertStudyEditor, { Radiograph } from './ExpertStudyEditor';
import { purposeName, historicalNotice } from './ExpertStudyOverview';
import { blankAssessment, post, validationRequest, validationAuth, VALIDATION_API, type Assessment, type Case, type Prediction, type Study } from './expertValidation';
import '../../components/DatasetValidationQueue.css';
import './ExpertStudyQuiz.css';

/**
 * Expert Study Quiz
 */

type Group = { study: Study; category: string; rows: Case[] };
type AnnotationAudit = { generated_at: string; images: Record<string, number>; localized_radiographic_bone_loss: Record<string, number>; bone_loss_pattern: Record<string, number>; derived_rbl: Record<string, number | string>; mgi_image_level: Record<string, number>; brar_image_level: Record<string, number>; limitations: string[] };
const names: Record<string, string> = { denpar: 'DenPAR', perio_kpt: 'Perio-KPT', brar: 'BRAR', gingivitis_mgi: 'Intraoral / MGI', unsupported: 'Other assigned cases' };
const guidance: Record<string, { title: string; text: string }> = {
  perio_kpt: { title: 'Review periodontal landmarks', text: 'Inspect the tooth, CEJ, bone crest, root apex, assessable surfaces, and the resulting bone-loss measurement.' },
  denpar: { title: 'Review the tooth annotation', text: 'Check tooth identity, boundary, visibility, separation from adjacent teeth, and suitability for segmentation evaluation.' },
  brar: { title: 'Record the maximum-loss site', text: 'Identify one maximum-loss tooth and surface, place CEJ, crest, and apex, then record bone loss and the age-normalized BRAR level.' },
  gingivitis_mgi: { title: 'Assess visible gingival inflammation', text: 'Use only visible features in this photograph. Record the highest visible MGI category, distribution, and your confidence.' },
};
const done = (row: Case) => row.own_latest?.decision === 'submitted';
function AuditCard({ title, data }: { title: string; data: Record<string, number | string> }) {
  return <section><h3>{title}</h3><dl>{Object.entries(data).map(([label, value]) => <div key={label}><dt>{label.replace(/_/g, ' ')}</dt><dd>{value}</dd></div>)}</dl></section>;
}

export default function ExpertStudyQuiz({ token, expertName, studies, onExit }: { token: string; expertName: string; studies: Study[]; onExit: () => void }) {
  const [groups, setGroups] = useState<Group[]>([]); const [selected, setSelected] = useState<string>('');
  const [caseId, setCaseId] = useState(''); const [assessment, setAssessment] = useState<Assessment>(blankAssessment);
  const [image, setImage] = useState(''); const [error, setError] = useState(''); const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false); const [loading, setLoading] = useState(true); const [reason, setReason] = useState('');
  const [savedState, setSavedState] = useState(''); const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [audit, setAudit] = useState<AnnotationAudit | null>(null);
  const [filter, setFilter] = useState<'all' | 'pending' | 'submitted'>('all');
  const key = (g: Group) => g.study.study_id + ':' + g.category;
  const group = groups.find(g => key(g) === selected); const current = group?.rows.find(r => r.case_id === caseId);
  const request = <T,>(path: string, init?: RequestInit) => validationRequest<T>(token, path, init);
  async function load() {
    const assigned = studies;
    const next = (await Promise.all(assigned.map(async study => {
      const rows = await request<Case[]>(`/studies/${study.study_id}/cases`);
      return [...new Set(rows.map(r => r.dataset_category || 'unsupported'))].map(category => ({ study, category, rows: rows.filter(r => (r.dataset_category || 'unsupported') === category) }));
    }))).flat().filter(group => ['denpar', 'perio_kpt', 'brar', 'gingivitis_mgi'].includes(group.category));
    setGroups(next);
    return next;
  }
  useEffect(() => { load().catch(e => setError(String(e))).finally(() => setLoading(false)); }, [token]);
  function open(row: Case) {
    const value = { ...blankAssessment(), ...(row.own_latest?.assessment || {}), quiz_answers: row.own_latest?.assessment.quiz_answers || {} };
    value.teeth = value.teeth.map(tooth => ({ ...tooth, annotation_provenance: !tooth.annotation_provenance || tooth.annotation_provenance === 'not_recorded' ? 'expert_created' : tooth.annotation_provenance, surfaces: tooth.surfaces.map(surface => ({ ...surface, annotation_provenance: !surface.annotation_provenance || surface.annotation_provenance === 'not_recorded' ? 'expert_created' : surface.annotation_provenance, rbl_percent: surface.rbl_percent ?? null, finding: surface.finding === 'uncertain' ? 'indeterminate' : surface.finding })) }));
    setCaseId(row.case_id); setAssessment(value); setSavedState(JSON.stringify(value)); setPrediction(null); setReason(''); setError(''); setMessage('');
  }
  function openSafely(row: Case) {
    if (JSON.stringify(assessment) !== savedState && !window.confirm('Open another image? Unsaved answers and annotation edits will be discarded.')) return;
    open(row);
  }
  function answer(name: string, value: string) { setAssessment(current => ({ ...current, quiz_answers: { ...current.quiz_answers, [name]: value } })); }
  function setAssessability(value: Assessment['assessability']) {
    if (value === 'not_assessable' && assessment.teeth.length && !window.confirm('Mark this image not assessable? The unsaved tooth and surface entries will be cleared because they cannot accompany a not-assessable submission.')) return;
    setAssessment(current => ({ ...current, assessability: value, quality: value === 'assessable' ? 'suitable' : value === 'partially_assessable' ? 'limited' : 'unusable', teeth: value === 'not_assessable' ? [] : current.teeth }));
  }
  useEffect(() => {
    setImage(''); if (!group || !caseId) return;
    const controller = new AbortController(); let url = '';
    fetch(`${VALIDATION_API}/studies/${group.study.study_id}/cases/${caseId}/image`, { headers: validationAuth(token), signal: controller.signal }).then(async r => { if (!r.ok) throw new Error('Image could not be loaded. Return to categories and retry.'); return r.blob(); }).then(blob => { if (!controller.signal.aborted) { url = URL.createObjectURL(blob); setImage(url); } }).catch(e => { if (!controller.signal.aborted) setError(String(e)); });
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url); };
  }, [selected, caseId, token]);
  async function save(decision: 'draft' | 'submitted') {
    if (!group || !current) return;
    setBusy(true); setError(''); setMessage('');
    try {
      const clean = structuredClone(assessment); clean.uncertainty_reasons = clean.uncertainty_reasons.filter(x => x.trim());
      clean.teeth.forEach(t => t.surfaces.forEach(s => { s.uncertainty_reasons = s.uncertainty_reasons.filter(x => x.trim()); }));
      if (decision === 'submitted') {
        const answered = (x: string) => x.trim() && x.trim() !== 'Not yet assessed';
        clean.uncertainty_reasons = clean.uncertainty_reasons.filter(answered);
        clean.teeth.forEach(t => {
          t.surfaces.forEach(s => { s.uncertainty_reasons = s.uncertainty_reasons.filter(answered); });
          [...t.roots.map(r => r.apex), ...t.surfaces.flatMap(s => [s.cej, s.crest])].forEach(m => { if (!answered(m.reason)) m.reason = ''; });
        });
      }
      // Update the accepted version immediately, even if a later refresh fails.
      const accepted = await request<NonNullable<Case['own_latest']>>(`/studies/${group.study.study_id}/cases/${caseId}/reviews`, post({ parent_id: current.own_latest?.record_id || null, decision, revision_reason: reason, assessment: clean }));
      const rows = group.rows.map(r => r.case_id === caseId ? { ...r, own_latest: accepted, own_history: [...r.own_history, accepted] } : r);
      setGroups(prev => prev.map(g => key(g) === selected ? { ...g, rows } : g)); setAssessment(accepted.assessment);
      setSavedState(JSON.stringify(accepted.assessment));
      if (decision === 'submitted') {
        try {
          const released = await request<Prediction>(`/studies/${group.study.study_id}/cases/${caseId}/predictions?preview=true`, { method: 'POST' });
          setPrediction(released);
          setMessage('Independent diagnosis submitted and locked. Model output is shown below as a separate comparison.');
        } catch (e) {
          setMessage(`Independent diagnosis submitted and locked. Model output is unavailable: ${e instanceof Error ? e.message : String(e)}`);
        }
      } else setMessage('Draft saved.');
    } catch (e) { setError(`Submission was not confirmed. Your answers are retained. ${e instanceof Error ? e.message : String(e)}`); }
    finally { setBusy(false); }
  }
  const submitted = group?.rows.filter(done).length || 0;
  const correctionCount = group?.rows.filter(row => done(row) && Object.values(row.own_latest?.assessment.quiz_answers || {}).some(value => value === 'incorrect' || value === 'correct_resubmit')).length || 0;
  const awaitingAdjudication = group?.rows.filter(row => row.status === 'awaiting_adjudication').length || 0;
  const radio = (name: string, label: string, options: [string, string][]) => <fieldset className="ev-quiz-question"><legend>{label}</legend>{options.map(([value, text]) => <label key={value}><input type="radio" name={name} checked={assessment.quiz_answers[name] === value} onChange={() => answer(name, value)} />{text}</label>)}</fieldset>;
  const visible = group?.rows.filter(row => filter === 'all' || (filter === 'pending' ? !done(row) : done(row))) || [];
  const nextPending = group?.rows.find(row => !done(row));
  const requiredKeys = !group ? [] : assessment.assessability === 'not_assessable' ? group.category === 'denpar' ? ['segmentation_suitability'] : [] : group.category === 'perio_kpt' ? ['tooth_identity', 'cej_landmark', 'crest_landmark', 'root_apex', 'surface_assessability', 'rbl_measurement', 'landmark_usability'] : group.category === 'denpar' ? ['tooth_identity', 'tooth_boundary', 'tooth_visibility', 'adjacent_separation', 'segmentation_suitability'] : group.category === 'brar' ? ['maximum_loss_fdi', 'maximum_loss_surface', 'bone_loss_percent', 'reviewer_brar', 'reviewer_level'] : ['highest_visible_mgi', 'inflammation_distribution', 'assessment_confidence'];
  const answeredCount = requiredKeys.filter(name => Boolean(assessment.quiz_answers[name])).length;
  const submissionIssue = (() => {
    if (!group || !current || !image) return 'Wait for the assigned image to load.';
    const hasReason = assessment.uncertainty_reasons.some(value => value.trim() && value.trim() !== 'Not yet assessed');
    if (assessment.assessability !== 'assessable' && !hasReason) return 'Add a short reason for limited or not-assessable image quality.';
    if (assessment.assessability === 'not_assessable') {
      if (group.category === 'denpar' && !assessment.quiz_answers.segmentation_suitability) return 'Choose the DenPAR segmentation suitability before submitting.';
      return null;
    }
    if (group.category !== 'gingivitis_mgi' && !assessment.cej_rule_confirmed) return 'Confirm that restoration or crown margins were not used as the CEJ.';
    const missing = requiredKeys.filter(name => !assessment.quiz_answers[name]);
    if (missing.length) return `Complete the ${missing.length === 1 ? 'remaining checklist answer' : `${missing.length} remaining checklist answers`} before submitting.`;
    if (group.category !== 'gingivitis_mgi' && !assessment.teeth.length) return 'Add at least one tooth assessment, or mark the image not assessable.';
    for (const tooth of assessment.teeth) {
      if (tooth.fdi && !/^[1-4][1-8]$/.test(tooth.fdi)) return 'Enter a valid two-digit FDI number, or leave it blank when identity cannot be determined.';
      if (tooth.surfaces.length !== 2) return 'Record separate mesial and distal surface findings for each tooth.';
      const unclear = tooth.surfaces.find(surface => (surface.finding === 'indeterminate' || surface.finding === 'not_assessable') && !surface.uncertainty_reasons.some(reason => reason.trim() && reason.trim() !== 'Not yet assessed'));
      if (unclear) return `Add a short reason for the ${unclear.surface} ${unclear.finding.replace('_', ' ')} finding.`;
    }
    return null;
  })();
  return <main className="dv-shell ev-workspace">
    <header className="dv-header"><div><span className="eyebrow">EXPERT DATASET VALIDATION</span><h1>{group ? `${names[group.category]} Validation` : 'My validation queue'}</h1><p><strong>{expertName}</strong> | One image. A focused checklist. A traceable expert submission.</p></div><button disabled={busy} onClick={onExit}>Switch expert</button></header>
    {error && <p role="alert" className="dv-error">{error}</p>}{message && <p role="status">{message}</p>}
    {loading && <p role="status">Loading your assignments...</p>}
    {!group && <><p>Choose an available dataset queue. Your reviews remain separate from other experts and from final evaluation.</p>
      {!loading && !groups.length && <p>No validation images are available. Ask the researcher to load the validation dataset.</p>}
      <div className="dv-cases">{groups.map(g => { const count = g.rows.filter(done).length; return <button key={key(g)} onClick={() => { setSelected(key(g)); setCaseId(''); setFilter('all'); }}><span className="dv-case-number">{count}/{g.rows.length}</span><div><strong>{names[g.category]}</strong><small>{g.study.title} | {purposeName(g.study.purpose)}</small></div><span className={`dv-badge ${count === g.rows.length ? 'approved' : 'draft'}`}>{count === g.rows.length ? 'Complete' : `${g.rows.length - count} remaining`}</span></button>; })}</div>
      <div className="dv-toolbar"><button disabled={busy || loading} onClick={async () => { setLoading(true); setError(''); try { await load(); } catch (e) { setError(String(e)); } finally { setLoading(false); } }}>Refresh assignments</button><button disabled={busy || !studies[0]} onClick={async () => { setBusy(true); setError(''); try { setAudit(await request<AnnotationAudit>(`/studies/${studies[0].study_id}/annotation-audit`)); } catch (e) { setError(String(e)); } finally { setBusy(false); } }}>View my annotation audit</button></div>
      {audit && <section className="ev-annotation-audit"><div className="ev-question-heading"><div><span className="ev-step-pill">DATASET AUDIT</span><h2>My expert-label coverage</h2></div><button onClick={() => setAudit(null)}>Close</button></div><p>Descriptive counts only. They do not establish adequate class representation.</p><div className="ev-audit-grid"><AuditCard title="Images" data={audit.images} /><AuditCard title="Localized radiographic bone loss" data={audit.localized_radiographic_bone_loss} /><AuditCard title="Bone-loss pattern" data={audit.bone_loss_pattern} /><AuditCard title="Derived RBL" data={audit.derived_rbl} /><AuditCard title="Image-level MGI" data={audit.mgi_image_level} /><AuditCard title="Image-level BRAR" data={audit.brar_image_level} /></div><ul>{audit.limitations.map(item => <li key={item}>{item}</li>)}</ul></section>}</>}
    {group && <>{!current && <><section className="dv-summary"><div><strong>{submitted} / {group.rows.length}</strong><span>images with submitted reviews</span><progress value={submitted} max={group.rows.length || 1} /></div><div><strong>{names[group.category]}</strong><span>{group.study.title}</span></div><button onClick={() => { setSelected(''); setFilter('all'); }}>Choose another dataset</button></section>
      <div className="dv-toolbar"><label>Show<select aria-label="Show" value={filter} onChange={event => setFilter(event.target.value as typeof filter)}><option value="all">All images</option><option value="pending">Pending / in progress</option><option value="submitted">Submitted</option></select></label><button className="dv-primary" disabled={!nextPending} onClick={() => nextPending && open(nextPending)}>Resume next pending image</button></div>
      <p className="dv-note">Personal completion remains separate from other experts, adjudication, and final model evaluation. After independent submissions are locked, the researcher releases the frozen model output for comparison.</p>
      <div className="dv-cases">{visible.map((row, index) => <button key={row.case_id} onClick={() => open(row)}><span className="dv-case-number">{index + 1}</span><div><strong>{row.case_id}</strong><small>{names[group.category]} | {row.status.replace(/_/g, ' ')}</small></div><span className={`dv-badge ${done(row) ? 'approved' : 'draft'}`}>{done(row) ? 'Submitted' : row.own_latest ? 'In progress' : 'Not started'}</span></button>)}</div>{!visible.length && <p>No images match this filter.</p>}
      {submitted === group.rows.length && <section className="dv-summary"><div><strong>Category complete</strong><span>{expertName} | {group.rows.length} assigned | {submitted} reviewed | {group.rows.length - submitted} remaining</span></div><div><strong>{correctionCount}</strong><span>requiring correction</span></div><div><strong>{awaitingAdjudication}</strong><span>awaiting adjudication</span></div></section>}</>}
      {current && <><div className="dv-toolbar ev-case-bar"><button disabled={busy} onClick={() => { if (JSON.stringify(assessment) !== savedState && !window.confirm('Return to queue? Unsaved answers and annotation edits will be discarded.')) return; setCaseId(''); setImage(''); setError(''); }}>← Queue</button><div><strong>Case {group.rows.indexOf(current) + 1} of {group.rows.length}</strong><small>{names[group.category]} validation</small></div><div className="ev-case-progress"><progress value={group.rows.indexOf(current) + 1} max={group.rows.length} /><span role="status">{JSON.stringify(assessment) === savedState ? 'All changes saved' : 'Unsaved changes'}</span></div><button disabled={busy || !image || current.review_locked} onClick={() => save('draft')}>Save progress</button></div>
      <section className="ev-task-guide"><span className="ev-step-pill">YOUR TASK</span><div><h2>{guidance[group.category].title}</h2><p>{guidance[group.category].text}</p></div></section>
      <ol className="ev-review-steps" aria-label="Validation steps"><li className="active"><span>1</span>Inspect image</li><li className="active"><span>2</span>Answer checklist</li><li><span>3</span>Submit and continue</li></ol>
      <details className="ev-study-details"><summary>Study details and validation boundaries</summary><p>{group.study.protocol.instructions}</p><p>{group.study.protocol.severity_definition}</p><p>{purposeName(group.study.purpose)}</p>{group.study.purpose === 'historical_image_expert_reference_review' && <p>{historicalNotice}</p>}<p>Protocol {group.study.protocol.version}. Approval: {group.study.protocol.approval_reference}. Patient independence: UNVERIFIED.</p><p>Personal completion does not release model scores or complete adjudication.</p>{group.category === 'perio_kpt' && group.study.model !== 'maskrcnn_perio_kpt' && <p>Landmark model comparison is not available with this study's frozen model.</p>}</details>
      <section className={`ev-quiz-case ev-dataset-${group.category}`}><div className="ev-blind-note">Independent review: model predictions, source labels, and other experts are hidden.</div>
        {group.category === 'brar' && <p><strong>Age used for BRAR calculation:</strong> {current.age_years} years. Published BRAR measurements and grade remain hidden.</p>}
        {!image ? <p role="status">Waiting for image.</p> : group.category === 'gingivitis_mgi' ? <Radiograph key={caseId} image={image} width={current.width} height={current.height} value={assessment} severity={[]} label="Intraoral gingival photograph" /> : <ExpertStudyEditor key={caseId} image={image} width={current.width} height={current.height} value={assessment} onChange={setAssessment} severity={group.study.protocol.severity_categories} dataset={group.category} hasPriorReview={current.own_history.length > 0} />}
        {prediction && <section className="ev-model-reveal" aria-label="Model output"><div className="ev-blind-note">MODEL OUTPUT — revealed after your diagnosis was submitted</div><h2>Frozen model result</h2><p>Review this output separately. It does not change your submitted diagnosis.</p><Radiograph image={image} width={current.width} height={current.height} value={blankAssessment()} severity={[]} model={prediction.output.segmentation.instances.map(i => ({ ...i, landmarks: prediction.output.landmarks?.instances.find(k => k.instance_id === i.instance_id)?.landmarks }))} label="Frozen model output" /></section>}
        <section className="ev-quiz-questions"><div className="ev-question-heading"><div><span className="ev-step-pill">STEP 2</span><h2>Validation checklist</h2></div><strong>{assessment.assessability === 'not_assessable' ? 'Marked not assessable' : `${answeredCount} of ${requiredKeys.length} answered`}</strong></div>
          <fieldset className="ev-quiz-question"><legend>1. Is this image suitable for the required {group.category === 'perio_kpt' ? 'periodontal landmarks' : group.category === 'gingivitis_mgi' ? 'visible gingival assessment' : 'tooth assessment'}?</legend>{[['assessable', 'Assessable'], ['partially_assessable', 'Partially assessable'], ['not_assessable', 'Not assessable']].map(([value, text]) => <label key={value}><input type="radio" name="assessability" checked={assessment.assessability === value} onChange={() => setAssessability(value as Assessment['assessability'])} />{text}</label>)}</fieldset>
          {assessment.assessability !== 'assessable' && <label>Reason<textarea value={assessment.uncertainty_reasons.filter(value => value !== 'Not yet assessed').join('\n')} onChange={event => setAssessment(current => ({ ...current, uncertainty_reasons: event.target.value.split('\n').filter(Boolean) }))} /></label>}
          {assessment.assessability !== 'not_assessable' && group.category === 'perio_kpt' && <>
            {radio('tooth_identity', '2. Is the tooth identity correct?', [['correct', 'Correct'], ['incorrect', 'Incorrect — requires correction'], ['unable', 'Unable to determine'], ['not_applicable', 'Not applicable']])}
            {radio('cej_landmark', '3. Is the CEJ correctly identified?', [['correct', 'Correctly identified'], ['incorrect', 'Visible but incorrectly located'], ['not_visible', 'Not visible'], ['uncertain', 'Uncertain']])}
            {radio('crest_landmark', '4. Is the alveolar bone crest correctly identified?', [['correct', 'Correctly identified'], ['incorrect', 'Visible but incorrectly located'], ['not_visible', 'Not visible'], ['uncertain', 'Uncertain']])}
            {radio('root_apex', '5. Is the root apex correctly identified?', [['correct', 'Correctly identified'], ['incorrect', 'Visible but incorrectly located'], ['not_visible', 'Not visible'], ['uncertain', 'Uncertain']])}
            {radio('surface_assessability', '6. Which surfaces are assessable?', [['both', 'Both mesial and distal'], ['mesial_only', 'Mesial only'], ['distal_only', 'Distal only'], ['neither', 'Neither']])}
            {radio('rbl_measurement', '7. Is the radiographic bone-loss measurement correct?', [['correct', 'Correct'], ['incorrect', 'Incorrect — requires correction'], ['not_measurable', 'Not measurable'], ['uncertain', 'Uncertain']])}
            {radio('landmark_usability', '8. Do the available landmarks support the required measurement?', [['yes', 'Yes'], ['no', 'No'], ['uncertain', 'Uncertain']])}
          </>}
          {group.category === 'denpar' && assessment.assessability !== 'not_assessable' && <>
            {radio('tooth_identity', '2. Is the tooth identity correct?', [['correct', 'Correct'], ['incorrect', 'Incorrect — requires correction'], ['uncertain', 'Uncertain']])}
            {radio('tooth_boundary', '3. Is the tooth boundary accurate?', [['correct', 'Correct'], ['incorrect', 'Requires correction'], ['uncertain', 'Uncertain'], ['not_assessable', 'Not assessable']])}
            {radio('tooth_visibility', '4. Is the tooth fully visible?', [['fully_visible', 'Fully visible'], ['partially_cropped', 'Partially cropped'], ['severely_cropped', 'Severely cropped'], ['uncertain', 'Uncertain']])}
            {radio('adjacent_separation', '5. Are adjacent teeth separated correctly?', [['correct', 'Correct'], ['incorrect', 'Incorrect'], ['uncertain', 'Uncertain']])}
          </>}
          {group.category === 'denpar' && radio('segmentation_suitability', '6. Is the annotation suitable for the approved segmentation evaluation?', [['accept', 'Accept'], ['correct_resubmit', 'Correct and resubmit'], ['exclude', 'Exclude with reason']])}
          {group.category === 'brar' && assessment.assessability !== 'not_assessable' && <>
            <label>2. FDI tooth with maximum radiographic bone loss<input aria-label="Maximum-loss FDI tooth" inputMode="numeric" pattern="[1-4][1-8]" maxLength={2} value={assessment.quiz_answers.maximum_loss_fdi || ''} onChange={event => answer('maximum_loss_fdi', event.target.value)} /></label>
            {radio('maximum_loss_surface', '3. Surface with maximum radiographic bone loss', [['mesial', 'Mesial'], ['distal', 'Distal']])}
            <label>4. Radiographic bone loss (%)<input aria-label="Bone-loss percentage" type="number" min="0" max="100" step="0.1" value={assessment.quiz_answers.bone_loss_percent || ''} onChange={event => { const loss = event.target.value; setAssessment(currentAssessment => ({ ...currentAssessment, quiz_answers: { ...currentAssessment.quiz_answers, bone_loss_percent: loss, reviewer_brar: loss && current.age_years ? (Number(loss) / current.age_years).toFixed(3) : '' } })); }} /></label>
            <label>5. BRAR (bone-loss percentage / age)<input aria-label="BRAR value" type="number" min="0" step="0.001" value={assessment.quiz_answers.reviewer_brar || ''} onChange={event => answer('reviewer_brar', event.target.value)} /></label>
            {radio('reviewer_level', '6. Expert BRAR level', [['1', 'Level 1 (<0.25)'], ['2', 'Level 2 (0.25–1.0)'], ['3', 'Level 3 (>1.0)']])}
            <p className="dv-note">Use the editor above to add the maximum-loss tooth and place its CEJ, alveolar crest, and root apex.</p>
          </>}
          {group.category === 'gingivitis_mgi' && assessment.assessability !== 'not_assessable' && <>
            {radio('highest_visible_mgi', '2. Highest visible Modified Gingival Index category', [['MGI0', 'MGI0 — no visible inflammation'], ['MGI1', 'MGI1 — mild visible change'], ['MGI2', 'MGI2 — moderate visible change'], ['MGI3', 'MGI3 — marked visible inflammation'], ['MGI4', 'MGI4 — severe visible inflammation']])}
            {radio('inflammation_distribution', '3. Distribution of the visible gingival finding', [['localized', 'Localized'], ['generalized', 'Generalized'], ['indeterminate', 'Indeterminate from this photograph']])}
            {radio('assessment_confidence', '4. Confidence in the image-level MGI assessment', [['high', 'High'], ['moderate', 'Moderate'], ['low', 'Low']])}
            <p className="dv-note">This records an image-level expert assessment. It does not establish tooth-specific localization, periodontitis diagnosis, or clinical probing findings.</p>
          </>}
          <label>Optional comments<textarea value={assessment.comments} onChange={event => setAssessment(current => ({ ...current, comments: event.target.value }))} /></label>
          {group.category !== 'gingivitis_mgi' && assessment.assessability !== 'not_assessable' && <label className="ev-check"><input type="checkbox" checked={assessment.cej_rule_confirmed} onChange={event => setAssessment(current => ({ ...current, cej_rule_confirmed: event.target.checked }))} />I did not use restoration or crown margins as CEJ.</label>}
        </section>
        {current.own_history.some(r => r.decision === 'submitted') && <label>Reason for revision<input value={reason} onChange={e => setReason(e.target.value)} /></label>}
        {current.review_locked || prediction ? <p className="ev-notice">This independent review is locked after submission/reveal. Corrections require adjudication.</p> : null}{submissionIssue && <p className="ev-notice" role="status">Before submitting: {submissionIssue}</p>}<div className="ev-form-actions ev-mobile-actions"><button disabled={busy || group.rows.indexOf(current) === 0} onClick={() => openSafely(group.rows[group.rows.indexOf(current) - 1])}>← Previous</button><button disabled={busy || !image || current.review_locked || !!prediction} onClick={() => save('draft')}>Save draft</button>{prediction && <button disabled={busy} onClick={() => { const next = group.rows.find(r => !done(r)); if (next) open(next); else setCaseId(''); }}>Continue to next →</button>}<button className="ev-primary" disabled={busy || !image || current.review_locked || !!prediction || Boolean(submissionIssue)} onClick={() => save('submitted')}>{busy ? 'Saving…' : 'Submit diagnosis'}</button></div>
        <details><summary>My saved versions ({current.own_history.length})</summary>{current.own_history.map(r => <p key={r.record_id}>Version {r.version}: {r.decision} | {r.created_at}</p>)}</details>
      </section></>}
    </>}
  </main>;
}
