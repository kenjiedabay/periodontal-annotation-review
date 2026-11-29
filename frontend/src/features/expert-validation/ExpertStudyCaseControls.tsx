import { useState } from 'react';
import { post, type Account, type Case } from './expertValidation';
import type { RunAction, StudyRequest } from './ExpertStudySetup';

/**
 * Expert Study Case Controls
 */

export default function ExpertStudyCaseControls({ current, accounts, base, request, run, reload, busy }: { current: Case; accounts: Account[]; base: string; request: StudyRequest; run: RunAction; reload: () => Promise<unknown>; busy: boolean }) {
  const [eligibility, setEligibility] = useState(current.eligibility); const [reason, setReason] = useState('');
  const [x, setX] = useState(''); const [y, setY] = useState(''); const [reference, setReference] = useState(''); const [verifier, setVerifier] = useState(''); const [calReason, setCalReason] = useState('');
  return <details><summary>Researcher eligibility and calibration</summary>
    <p>Eligibility changes create audit versions and cannot alter the original dataset or split. Final-evaluation exposure gates still apply.</p>
    <label>Case eligibility<select value={eligibility} onChange={e => setEligibility(e.target.value)}>{['eligible', 'unresolved', 'excluded'].map(v => <option key={v}>{v}</option>)}</select></label><label>Eligibility change reason<input value={reason} onChange={e => setReason(e.target.value)} /></label><button disabled={busy} onClick={() => run(async () => { await request(base + '/eligibility', post({ parent_id: current.manifest?.eligibility_record_id || null, eligibility, reason })); await reload(); })}>Save eligibility version</button>
    <h4>Optional validated image calibration</h4><p>Use independently verified calibration in the original image grid. Never infer physical scale from display size or image DPI. Without calibration, distances remain pixels.</p>
    <div className="ev-grid"><label>Millimeters per pixel horizontally<input type="number" min="0" step="any" value={x} onChange={e => setX(e.target.value)} /></label><label>Millimeters per pixel vertically<input type="number" min="0" step="any" value={y} onChange={e => setY(e.target.value)} /></label><label>Qualified calibration verifier<select value={verifier} onChange={e => setVerifier(e.target.value)}><option value="">Select verified expert</option>{accounts.filter(a => a.qualified).map(a => <option key={a.code}>{a.code}</option>)}</select></label></div>
    <label>Calibration source reference<input value={reference} onChange={e => setReference(e.target.value)} /></label><label>Calibration verification / revision reason<textarea value={calReason} onChange={e => setCalReason(e.target.value)} /></label><button disabled={busy} onClick={() => run(async () => { await request(base + '/calibration', post({ parent_id: current.calibration?.record_id || null, mm_per_pixel_x: Number(x), mm_per_pixel_y: Number(y), calibration_reference: reference, verified_by: verifier, reason: calReason })); await reload(); })}>Save calibration version</button>
    <details><summary>Anonymous source manifest</summary><pre>{JSON.stringify(current.manifest, null, 2)}</pre></details>
  </details>;
}
