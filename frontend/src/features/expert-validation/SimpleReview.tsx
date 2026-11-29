import { useEffect, useMemo, useState } from 'react';
import { Radiograph } from './ExpertStudyEditor';
import { blankAssessment, blankMark, blankTooth, post, validationAuth, validationRequest, VALIDATION_API, type Assessment, type Case, type Point, type Review, type Study, type Tooth } from './expertValidation';
import { CATEGORY_NAMES, brarLevel, cap, decided, isToothCategory, isUnanswered, markOf, prepareForSave, submissionIssues, toothSlots, type Category, type Slot } from './simpleValidationLogic';

/**
 * One image, three steps: check the image, mark findings, review and submit.
 */

type Step = 'image' | 'mark' | 'submit';
const STEP_LABEL: Record<Step, string> = { image: 'Check image', mark: 'Mark findings', submit: 'Review and submit' };
const PLACEHOLDER = 'Not yet assessed';

type Props = { token: string; study: Study; category: Category; row: Case; index: number; total: number; notice: string; onSaved: (review: Review, decision: 'draft' | 'submitted') => void; onExit: () => void };

function Choice({ legend, name, value, options, onChange }: { legend: string; name: string; value: string; options: [string, string][]; onChange: (value: string) => void }) {
  return <fieldset className="sv-choice"><legend>{legend}</legend><div>{options.map(([v, text]) => <label key={v}><input type="radio" name={name} checked={value === v} onChange={() => onChange(v)} />{text}</label>)}</div></fieldset>;
}

function initial(row: Case): Assessment {
  const saved = row.own_latest?.assessment;
  const value: Assessment = { ...blankAssessment(), ...(saved || {}), quiz_answers: { ...(saved?.quiz_answers || {}) } };
  const provenance = (p?: string) => (!p || p === 'not_recorded' ? 'expert_created' : p) as Tooth['annotation_provenance'];
  value.teeth = value.teeth.map(t => ({ ...t, annotation_provenance: provenance(t.annotation_provenance), surfaces: t.surfaces.map(s => ({ ...s, annotation_provenance: provenance(s.annotation_provenance), rbl_percent: s.rbl_percent ?? null, finding: s.finding === 'uncertain' ? 'indeterminate' : s.finding })) }));
  return value;
}

function createTooth(): Tooth {
  const t = blankTooth();
  t.roots = [{ root_id: 'root-1', apex: blankMark() }];
  t.surfaces.forEach(s => { s.root_id = 'root-1'; });
  return t;
}

export default function SimpleReview({ token, study, category, row, index, total, notice, onSaved, onExit }: Props) {
  const [assessment, setAssessment] = useState<Assessment>(() => initial(row));
  const [saved, setSaved] = useState(() => JSON.stringify(initial(row)));
  const [step, setStep] = useState<Step>('image');
  const [image, setImage] = useState('');
  const [sel, setSel] = useState(0);
  const [target, setTarget] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const isTooth = isToothCategory(category);
  const notAssessable = assessment.assessability === 'not_assessable';
  const steps: Step[] = notAssessable ? ['image', 'submit'] : ['image', 'mark', 'submit'];
  const current: Step = steps.includes(step) ? step : 'image';
  const at = steps.indexOf(current);
  const dirty = JSON.stringify(assessment) !== saved;
  const locked = Boolean(row.review_locked);
  const slots = useMemo(() => assessment.teeth.map((t, i) => toothSlots(t, i)), [assessment.teeth]);
  const selected = Math.min(sel, Math.max(0, assessment.teeth.length - 1));
  const tooth = assessment.teeth[selected];
  const toothSlotList = slots[selected] || [];
  const issues = submissionIssues(assessment, category, { imageReady: Boolean(image), age: row.age_years });
  const answers = assessment.quiz_answers;
  const edit = (fn: (d: Assessment) => void) => setAssessment(cur => { const d = structuredClone(cur); fn(d); return d; });
  const answer = (key: string, value: string) => edit(d => { d.quiz_answers[key] = value; });

  useEffect(() => {
    const controller = new AbortController(); let url = '';
    fetch(`${VALIDATION_API}/studies/${study.study_id}/cases/${row.case_id}/image`, { headers: validationAuth(token), signal: controller.signal })
      .then(r => { if (!r.ok) throw new Error('The image could not be loaded. Go back to the queue and try again.'); return r.blob(); })
      .then(blob => { if (!controller.signal.aborted) { url = URL.createObjectURL(blob); setImage(url); } })
      .catch(e => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e)); });
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url); };
  }, [token, study.study_id, row.case_id]);

  function leave() { if (dirty && !window.confirm('Go back to the queue? Unsaved changes will be lost.')) return; onExit(); }

  function setAssessability(value: Assessment['assessability']) {
    if (value === 'not_assessable' && assessment.teeth.length && !window.confirm('Mark this image not assessable? Your tooth markings will be cleared.')) return;
    setTarget(null);
    edit(d => { d.assessability = value; d.quality = value === 'assessable' ? 'suitable' : value === 'partially_assessable' ? 'limited' : 'unusable'; if (value === 'not_assessable') d.teeth = []; });
  }

  function setFinding(si: number, value: string) {
    setTarget(null);
    edit(d => {
      const s = d.teeth[selected].surfaces[si]; s.finding = value;
      s.uncertainty_reasons = value === 'indeterminate' ? [''] : [];
      if (value === 'absent') { s.pattern = 'indeterminate'; s.severity = 'indeterminate'; }
      if (value === 'present' && s.severity === 'uncertain') s.severity = 'indeterminate';
    });
  }

  function place(p: Point) {
    if (!target) return;
    if (target.startsWith('mask:')) { edit(d => { d.teeth[Number(target.slice(5))].mask_polygon.push(p); }); return; }
    const slot = toothSlotList.find(s => s.id === target); if (!slot) return;
    const next = toothSlotList.slice(toothSlotList.indexOf(slot) + 1).find(s => !decided(s.mark));
    edit(d => { const m = markOf(d, slot); m.state = 'visible'; m.point = p; m.reason = ''; });
    setTarget(next ? next.id : null);
  }

  function skip(slot: Slot) {
    const next = toothSlotList.slice(toothSlotList.indexOf(slot) + 1).find(s => !decided(s.mark));
    edit(d => { const m = markOf(d, slot); m.state = 'not_visible'; m.point = null; m.reason = 'Not visible on this image'; });
    if (target === slot.id) setTarget(next ? next.id : null);
  }

  async function save(decision: 'draft' | 'submitted') {
    setBusy(true); setError('');
    try {
      const body = prepareForSave(assessment, category, row.age_years, decision);
      const accepted = await validationRequest<Review>(token, `/studies/${study.study_id}/cases/${row.case_id}/reviews`, post({ parent_id: row.own_latest?.record_id || null, decision, revision_reason: reason, assessment: body }));
      setAssessment(accepted.assessment); setSaved(JSON.stringify(accepted.assessment));
      onSaved(accepted, decision);
    } catch (e) {
      setError(`Not saved. Your answers are still here. ${e instanceof Error ? e.message : String(e)}`);
    } finally { setBusy(false); }
  }

  const nextUndecided = toothSlotList.find(s => !decided(s.mark));
  const activeSlot = target && !target.startsWith('mask:') ? toothSlotList.find(s => s.id === target) : undefined;
  const prompt = target?.startsWith('mask:') ? `Click around the outline of tooth ${tooth?.fdi || ''}. Select Done when finished.`
    : activeSlot ? `Click the ${activeSlot.label.toLowerCase()} on the image.` : null;

  const SlotRow = (slot: Slot) => {
    const placed = slot.mark.state === 'visible' && slot.mark.point;
    return <li key={slot.id} className={target === slot.id ? 'sv-slot sv-slot-active' : 'sv-slot'}>
      <div><strong>{slot.label}</strong><small>{placed ? `Placed at ${Math.round(slot.mark.point![0])}, ${Math.round(slot.mark.point![1])}` : slot.mark.state === 'not_visible' ? 'Skipped: not visible' : 'Not placed yet'}</small></div>
      <button type="button" onClick={() => setTarget(slot.id)}>{placed ? 'Move' : 'Place'}</button>
      <button type="button" onClick={() => skip(slot)}>Not visible</button>
    </li>;
  };

  const placedCount = slots.flat().filter(s => decided(s.mark)).length;
  const requiredCount = slots.flat().length;
  const brarSites = assessment.teeth.flatMap(t => t.surfaces.filter(s => s.finding === 'present' && t.fdi).map(s => ({ value: `${t.fdi}:${s.surface}`, text: `Tooth ${t.fdi}, ${s.surface}` })));
  const ageText = row.age_years ? `${row.age_years} years` : 'not recorded';

  return <div className="sv-review">
    <div className="sv-topbar">
      <button onClick={leave} disabled={busy}>← Queue</button>
      <div><strong>Image {index + 1} of {total}</strong><small>{CATEGORY_NAMES[category]}</small></div>
      <span role="status" className={dirty ? 'sv-dirty' : 'sv-saved'}>{dirty ? 'Unsaved changes' : 'Saved'}</span>
    </div>
    {notice && <p className="sv-ok" role="status">{notice}</p>}
    {error && <p className="sv-error" role="alert">{error}</p>}
    {locked && <p className="sv-note">This review is locked because comparison has been released. Corrections now go through adjudication.</p>}
    <ol className="sv-steps" aria-label="Review steps">{steps.map((s, i) => <li key={s} className={s === current ? 'on' : i < at ? 'done' : ''}><button type="button" disabled={i > at && issues.length > 0 && s === 'submit'} onClick={() => setStep(s)}>{STEP_LABEL[s]}</button></li>)}</ol>

    <div className="sv-layout">
      <div className="sv-image" data-placing={Boolean(target)}>
        <p className="sv-blind">Independent review: model predictions, source labels and other experts’ answers are hidden.</p>
        {image && <div className="sv-zoom" aria-label="Image zoom controls"><span>Zoom {Math.round(zoom * 100)}%</span><button type="button" disabled={zoom <= 1} onClick={() => setZoom(value => Math.max(1, value - .25))}>−</button><button type="button" disabled={zoom === 1} onClick={() => setZoom(1)}>Reset</button><button type="button" disabled={zoom >= 3} onClick={() => setZoom(value => Math.min(3, value + .25))}>+</button></div>}
        {current === 'mark' && isTooth && <div className="sv-prompt" role="status"><span>{prompt || (tooth ? 'Choose a point in the list, or start with the next one.' : 'Add a tooth to begin marking.')}</span>{target ? <button onClick={() => setTarget(null)}>Done</button> : nextUndecided && <button className="sv-primary" onClick={() => setTarget(nextUndecided.id)}>Place next point</button>}</div>}
        {image ? <Radiograph image={image} width={row.width} height={row.height} value={assessment} severity={[]} zoom={zoom} onPoint={current === 'mark' && target ? place : undefined} label={isTooth ? 'Radiograph with your annotations' : 'Intraoral gingival photograph'} /> : <p className="sv-loading" role="status">Loading image…</p>}
      </div>

      <div className="sv-panel">
        {current === 'image' && <>
          <h2>{category === 'gingivitis_mgi' ? 'Can you assess the gingiva in this photo?' : category === 'perio_kpt' ? 'Can you see the periodontal landmarks?' : 'Can you assess the teeth in this image?'}</h2>
          <Choice legend="Image suitability" name="assessability" value={assessment.assessability} onChange={v => setAssessability(v as Assessment['assessability'])} options={[['assessable', 'Yes, clearly'], ['partially_assessable', 'Partly'], ['not_assessable', 'No']]} />
          {!assessment.assessability || assessment.assessability !== 'assessable' ? <label>Why?<textarea value={assessment.uncertainty_reasons.filter(x => x !== PLACEHOLDER).join('\n')} onChange={e => edit(d => { d.uncertainty_reasons = e.target.value.split('\n'); })} placeholder="For example: blurred, cropped, overlapping teeth" /></label> : null}
          <p className="sv-hint">{notAssessable ? 'Nothing else to mark. Continue to review and submit.' : 'Next you will mark your findings directly on the image.'}</p>
        </>}

        {current === 'mark' && category === 'gingivitis_mgi' && <>
          <h2>Assess visible gingival inflammation</h2>
          <Choice legend="Highest visible MGI category" name="mgi" value={answers.highest_visible_mgi || ''} onChange={v => answer('highest_visible_mgi', v)} options={[['MGI0', 'MGI0: no visible inflammation'], ['MGI1', 'MGI1: mild'], ['MGI2', 'MGI2: moderate'], ['MGI3', 'MGI3: marked'], ['MGI4', 'MGI4: severe']]} />
          <Choice legend="Distribution" name="dist" value={answers.inflammation_distribution || ''} onChange={v => answer('inflammation_distribution', v)} options={[['localized', 'Localized'], ['generalized', 'Generalized'], ['indeterminate', 'Can’t tell from this photo']]} />
          <Choice legend="Your confidence" name="conf" value={answers.assessment_confidence || ''} onChange={v => answer('assessment_confidence', v)} options={[['high', 'High'], ['moderate', 'Moderate'], ['low', 'Low']]} />
          <p className="sv-hint">This is an image-level assessment only. It does not localize to a tooth or diagnose periodontitis.</p>
        </>}

        {current === 'mark' && isTooth && <>
          <h2>Mark bone loss tooth by tooth</h2>
          <div className="sv-teeth" role="tablist" aria-label="Teeth">
            {assessment.teeth.map((t, i) => <button key={t.tooth_key} role="tab" aria-selected={i === selected} className={i === selected ? 'on' : ''} onClick={() => { setSel(i); setTarget(null); }}>{t.fdi ? `Tooth ${t.fdi}` : 'New tooth'}</button>)}
            <button onClick={() => { edit(d => { d.teeth.push(createTooth()); }); setSel(assessment.teeth.length); setTarget(null); }}>+ Add tooth</button>
          </div>
          {!tooth && <p className="sv-empty">No teeth yet. Add the tooth you are assessing. Enter an FDI number only when its identity is clear; otherwise leave it blank and record what you can assess on each side.</p>}
          {tooth && <>
            <label>FDI tooth number (optional)<input aria-label="FDI tooth number (optional)" inputMode="numeric" pattern="[1-4][1-8]" maxLength={2} value={tooth.fdi || ''} onChange={e => edit(d => { d.teeth[selected].fdi = e.target.value || null; })} placeholder="Leave blank if unknown" /><small>Use a number only when tooth identity is clear from the radiograph and available orientation/context.</small></label>
            {tooth.surfaces.map((s, si) => {
              const unanswered = isUnanswered(s);
              return <fieldset key={s.surface} className="sv-surface"><legend>{cap(s.surface)} side</legend>
                <Choice legend="Bone loss on this side" name={`f-${selected}-${si}`} value={unanswered ? '' : s.finding} onChange={v => setFinding(si, v)} options={[['present', 'Evident'], ['absent', 'Not evident'], ['indeterminate', 'Can’t tell']]} />
                {s.finding === 'indeterminate' && !unanswered && <label>Why can’t you tell?<input value={s.uncertainty_reasons.join(' ')} onChange={e => edit(d => { d.teeth[selected].surfaces[si].uncertainty_reasons = [e.target.value]; })} /></label>}
                {s.finding === 'present' && <>
                  <div className="sv-row">
                    <label>Pattern<select value={s.pattern} onChange={e => edit(d => { d.teeth[selected].surfaces[si].pattern = e.target.value; })}><option value="horizontal">Horizontal</option><option value="angular">Angular / vertical</option><option value="indeterminate">Can’t tell</option></select></label>
                    {study.protocol.severity_categories.length > 0 && <label>Severity<select value={s.severity} onChange={e => edit(d => { d.teeth[selected].surfaces[si].severity = e.target.value; })}>{[...study.protocol.severity_categories, 'indeterminate'].map(x => <option key={x} value={x}>{x === 'indeterminate' ? 'Can’t tell' : x}</option>)}</select></label>}
                    {tooth.roots.length > 1 && <label>Root<select value={s.root_id || ''} onChange={e => edit(d => { d.teeth[selected].surfaces[si].root_id = e.target.value || null; })}>{tooth.roots.map(r => <option key={r.root_id} value={r.root_id}>{r.root_id}</option>)}</select></label>}
                  </div>
                  <ul className="sv-slots">{toothSlotList.filter(x => x.side === si).map(SlotRow)}</ul>
                </>}
              </fieldset>;
            })}
            {toothSlotList.some(x => x.kind === 'apex') && <fieldset className="sv-surface"><legend>Root</legend>
              <ul className="sv-slots">{toothSlotList.filter(x => x.kind === 'apex').map(SlotRow)}</ul>
              <button type="button" onClick={() => edit(d => { const t = d.teeth[selected]; t.roots.push({ root_id: `root-${t.roots.length + 1}`, apex: blankMark() }); })}>+ Add another root</button>
            </fieldset>}
            {category === 'denpar' && <div className="sv-row"><button onClick={() => setTarget(`mask:${selected}`)}>Outline tooth</button><button onClick={() => edit(d => { d.teeth[selected].mask_polygon.pop(); })}>Undo last point</button><button onClick={() => { edit(d => { d.teeth[selected].mask_polygon = []; }); setTarget(null); }}>Clear outline</button><small>{tooth.mask_polygon.length} outline points. The outline is optional but needed for a “correct” boundary.</small></div>}
            <button className="sv-danger" onClick={() => { if (!window.confirm('Remove this tooth from your review?')) return; edit(d => { d.teeth.splice(selected, 1); }); setSel(0); setTarget(null); }}>Remove this tooth</button>
          </>}

          {category === 'denpar' && <>
            <Choice legend="How much of the tooth is visible?" name="vis" value={answers.tooth_visibility || ''} onChange={v => answer('tooth_visibility', v)} options={[['fully_visible', 'Fully visible'], ['partially_cropped', 'Partly cropped'], ['severely_cropped', 'Severely cropped'], ['uncertain', 'Uncertain']]} />
            <Choice legend="Are neighbouring teeth separated correctly?" name="sep" value={answers.adjacent_separation || ''} onChange={v => answer('adjacent_separation', v)} options={[['correct', 'Yes'], ['incorrect', 'No'], ['uncertain', 'Uncertain']]} />
          </>}

          {category === 'brar' && <fieldset className="sv-surface"><legend>Maximum bone loss (BRAR)</legend>
            <p className="sv-hint">Protocol: identify and measure the single radiographically worst assessable tooth surface in this panoramic image. This gives an expert BRAR reference. It is an added expert-reference protocol, not the dataset’s published measurement rule.</p>
            <p className="sv-hint">Comparison with the model is image-level only. This model does not produce per-tooth landmarks.</p>
            <p className="sv-hint">Age used for the calculation: {ageText}.</p>
            <label>Site with the most bone loss<select value={answers.maximum_loss_fdi ? `${answers.maximum_loss_fdi}:${answers.maximum_loss_surface}` : ''} onChange={e => { const [fdi, surface] = e.target.value.split(':'); edit(d => { d.quiz_answers.maximum_loss_fdi = fdi || ''; d.quiz_answers.maximum_loss_surface = surface || ''; }); }}><option value="">Choose a site you marked as evident</option>{brarSites.map(x => <option key={x.value} value={x.value}>{x.text}</option>)}</select></label>
            <label>Expert-measured bone loss at the worst site (%)<input type="number" min="0" max="100" step="0.1" value={answers.bone_loss_percent || ''} onChange={e => answer('bone_loss_percent', e.target.value)} /></label>
            {answers.bone_loss_percent && row.age_years ? <output>BRAR {(Number(answers.bone_loss_percent) / row.age_years).toFixed(3)} · Level {brarLevel(Number(answers.bone_loss_percent) / row.age_years)}</output> : <small>BRAR and level are calculated once you enter the percentage.</small>}
            <label>Second candidate site (optional)<input value={answers.second_candidate_note || ''} onChange={e => answer('second_candidate_note', e.target.value)} placeholder="e.g. Tooth 46 distal, if it was a close call" /></label>
            <small>This note only helps adjudication. It is not a second measurement and is not used in scoring.</small>
          </fieldset>}
        </>}

        {current === 'submit' && <>
          <h2>Review and submit</h2>
          <dl className="sv-summary">
            <div><dt>Image</dt><dd>{{ assessable: 'Assessable', partially_assessable: 'Partly assessable', not_assessable: 'Not assessable' }[assessment.assessability] || assessment.assessability}</dd></div>
            {isTooth && !notAssessable && <><div><dt>Teeth</dt><dd>{assessment.teeth.length}</dd></div><div><dt>Points decided</dt><dd>{placedCount} of {requiredCount}</dd></div></>}
            {category === 'gingivitis_mgi' && !notAssessable && <div><dt>MGI</dt><dd>{answers.highest_visible_mgi || 'Not answered'}</dd></div>}
          </dl>
          {category === 'denpar' && <Choice legend="Is this annotation suitable for segmentation evaluation?" name="seg" value={answers.segmentation_suitability || ''} onChange={v => answer('segmentation_suitability', v)} options={[['accept', 'Accept'], ['correct_resubmit', 'Correct and resubmit'], ['exclude', 'Exclude, with a reason in comments']]} />}
          {isTooth && !notAssessable && <label className="sv-check"><input type="checkbox" checked={assessment.cej_rule_confirmed} onChange={e => edit(d => { d.cej_rule_confirmed = e.target.checked; })} />I did not use restoration or crown margins as the CEJ.</label>}
          <label>Comments (optional)<textarea value={assessment.comments} onChange={e => edit(d => { d.comments = e.target.value; })} /></label>
          {row.own_history.some(r => r.decision === 'submitted') && <label>Reason for revising<input value={reason} onChange={e => setReason(e.target.value)} /></label>}
          {issues.length > 0 ? <div className="sv-issues"><strong>Before you can submit</strong><ul>{issues.map((x, i) => <li key={i}>{x}</li>)}</ul></div> : <p className="sv-ok">Everything needed is filled in.</p>}
        </>}
      </div>
    </div>

    <div className="sv-actions">
      <button disabled={busy || at === 0} onClick={() => { setTarget(null); setStep(steps[at - 1]); }}>Back</button>
      <button disabled={busy || !image || locked} onClick={() => void save('draft')}>Save draft</button>
      {at < steps.length - 1
        ? <button className="sv-primary" disabled={busy} onClick={() => { setTarget(null); setStep(steps[at + 1]); }}>Next: {STEP_LABEL[steps[at + 1]].toLowerCase()}</button>
        : <button className="sv-primary" disabled={busy || locked || issues.length > 0} onClick={() => void save('submitted')}>{busy ? 'Saving…' : 'Submit and continue'}</button>}
    </div>
  </div>;
}
