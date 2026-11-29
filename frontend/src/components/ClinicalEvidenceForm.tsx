import { useState } from 'react';
import type { Clinical, Visit } from '../lib/expertCorrection';

export default function ClinicalEvidenceForm({ value, onChange }: { value: Clinical; onChange: (v: Clinical) => void }) {
  const update = (patch: Partial<Clinical>) => onChange({ ...value, ...patch });
  return <details className="ec-clinical"><summary>Clinical evidence for disease, severity and follow-up <span>Optional</span></summary>
    <p>Transcribe documented clinical findings only. Leave unavailable fields blank. These records require a source and linkage audit before use as training labels.</p>
    <div className="ec-fields">
      <label>Anonymous patient group<input value={value.patient_group_id} onChange={e => update({ patient_group_id: e.target.value })} placeholder="e.g. study-023" /></label>
      <label>Anonymous clinician ID<input value={value.clinician_id} onChange={e => update({ clinician_id: e.target.value })} /></label>
      <label>Clinical record reference<input value={value.record_reference} onChange={e => update({ record_reference: e.target.value })} placeholder="De-identified reference ID" /></label>
      <label>Examination date<input type="date" value={value.examination_date || ''} onChange={e => update({ examination_date: e.target.value || null })} /></label>
      <label>Recorded clinical diagnosis<select value={value.diagnosis} onChange={e => update({ diagnosis: e.target.value, stage: 'not_available', grade: 'not_available' })}><option value="not_available">Not available</option><option value="periodontal_health">Periodontal health</option><option value="gingivitis">Gingivitis</option><option value="periodontitis">Periodontitis</option><option value="other">Other documented diagnosis</option></select></label>
      <label>Clinician-recorded periodontitis stage<select disabled={value.diagnosis !== 'periodontitis'} value={value.stage} onChange={e => update({ stage: e.target.value })}><option value="not_available">Not available</option>{['I', 'II', 'III', 'IV'].map(x => <option key={x}>{x}</option>)}</select></label>
      <label>Clinician-recorded grade<select disabled={value.diagnosis !== 'periodontitis'} value={value.grade} onChange={e => update({ grade: e.target.value })}><option value="not_available">Not available</option>{['A', 'B', 'C'].map(x => <option key={x}>{x}</option>)}</select></label>
    </div>
    <p className="dv-note">Stage and grade are entered from the clinical record. Neither is calculated from the annotations or used as a forecast.</p>
    <h3>Dated site measurements</h3><p className="dv-note">Add baseline and follow-up records for the same patient, tooth and site. Include treatment context. Dates alone do not establish progression.</p>
    {value.visits.map((v, i) => <div className="ec-visit" key={`${v.visit_date}-${v.tooth_fdi}-${v.site}`}><div><strong>{v.visit_date} · Tooth {v.tooth_fdi} / {v.site}</strong><p>CAL: {v.cal_mm ?? 'not available'} mm · PD: {v.probing_depth_mm ?? 'not available'} mm</p><small>{v.record_reference}</small></div><button onClick={() => update({ visits: value.visits.filter((_, n) => n !== i) })}>Remove visit</button></div>)}
    <VisitEntry onAdd={visit => update({ visits: [...value.visits, visit] })} />
    <label>Clinical evidence notes<textarea rows={3} value={value.notes} onChange={e => update({ notes: e.target.value })} placeholder="Missing evidence, source context or linkage questions. Do not enter patient names." /></label>
  </details>;
}

function VisitEntry({ onAdd }: { onAdd: (v: Visit) => void }) {
  const [open, setOpen] = useState(false);
  const [visit, setVisit] = useState<Visit>({ record_reference: '', visit_date: '', tooth_fdi: '', site: 'MB', cal_mm: null, probing_depth_mm: null, bleeding_on_probing: null, treatment_context: '' });
  const valid = /^[A-Za-z0-9_.:-]+$/.test(visit.record_reference) && visit.visit_date && /^[1-4][1-8]$/.test(visit.tooth_fdi) && (visit.cal_mm !== null || visit.probing_depth_mm !== null || visit.bleeding_on_probing !== null);
  return <div className="ec-visit-entry">{!open ? <button onClick={() => setOpen(true)}>Add dated measurement</button> : <><div className="ec-fields">
    <label>Visit record reference<input value={visit.record_reference} onChange={e => setVisit({ ...visit, record_reference: e.target.value })} /></label>
    <label>Visit date<input type="date" value={visit.visit_date} onChange={e => setVisit({ ...visit, visit_date: e.target.value })} /></label>
    <label>Tooth FDI<input value={visit.tooth_fdi} maxLength={2} onChange={e => setVisit({ ...visit, tooth_fdi: e.target.value })} /></label>
    <label>Measurement site<select value={visit.site} onChange={e => setVisit({ ...visit, site: e.target.value })}>{['MB', 'B', 'DB', 'ML', 'L', 'DL'].map(site => <option key={site}>{site}</option>)}</select></label>
    <label>Clinical attachment loss (mm)<input type="number" min="0" max="30" step="0.1" value={visit.cal_mm ?? ''} onChange={e => setVisit({ ...visit, cal_mm: e.target.value === '' ? null : Number(e.target.value) })} /></label>
    <label>Probing depth (mm)<input type="number" min="0" max="20" step="0.1" value={visit.probing_depth_mm ?? ''} onChange={e => setVisit({ ...visit, probing_depth_mm: e.target.value === '' ? null : Number(e.target.value) })} /></label>
    <label>Bleeding on probing<select value={visit.bleeding_on_probing === null ? '' : String(visit.bleeding_on_probing)} onChange={e => setVisit({ ...visit, bleeding_on_probing: e.target.value === '' ? null : e.target.value === 'true' })}><option value="">Not available</option><option value="true">Yes</option><option value="false">No</option></select></label>
  </div><label>Treatment context<textarea value={visit.treatment_context} onChange={e => setVisit({ ...visit, treatment_context: e.target.value })} placeholder="Record treatment between visits, or state that it is not available." /></label><div className="dv-toolbar"><button disabled={!valid} onClick={() => { onAdd(visit); setVisit({ ...visit, record_reference: '', visit_date: '', cal_mm: null, probing_depth_mm: null, bleeding_on_probing: null, treatment_context: '' }); setOpen(false); }}>Add measurement to record</button><button onClick={() => setOpen(false)}>Cancel measurement</button></div></>}</div>;
}
