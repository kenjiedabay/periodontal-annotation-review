import { useEffect, useMemo, useState } from 'react';
import { VALIDATION_API, validationAuth, validationRequest, type Account, type Case, type Comparison, type Study } from './expertValidation';
import ExpertStudyOverview, { type StudyStep } from './ExpertStudyOverview';
import ExpertStudyQuiz from './ExpertStudyQuiz';
import ExpertStudyComparison from './ExpertStudyComparison';
import ExpertStudyReport from './ExpertStudyReport';
import { CaseSetup } from './ExpertStudySetup';
import ExpertStudyCaseControls from './ExpertStudyCaseControls';
import './ExpertStudyWorkspace.css';

type Session = { token: string; account: Account };

/** Full researcher/reviewer/adjudicator workflow for the model-expert runbook. */
export default function ExpertEvaluationWorkspace({ onExit }: { onExit: () => void }) {
  const [code, setCode] = useState('');
  const [session, setSession] = useState<Session | null>(null);
  const [studies, setStudies] = useState<Study[]>([]);
  const [studyId, setStudyId] = useState('');
  const [cases, setCases] = useState<Case[]>([]);
  const [accounts, setAccounts] = useState<Account[]>([]);
  const [progress, setProgress] = useState<any>(null);
  const [step, setStep] = useState<StudyStep>('setup');
  const [caseId, setCaseId] = useState('');
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [image, setImage] = useState('');
  const [report, setReport] = useState<Record<string, unknown> | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const study = studies.find(item => item.study_id === studyId) || null;
  const current = cases.find(item => item.case_id === caseId) || null;
  const request = <T,>(path: string, init?: RequestInit) => validationRequest<T>(session!.token, path, init);
  const run = (action: () => Promise<void>) => { setBusy(true); setError(''); action().catch(e => setError(e instanceof Error ? e.message : String(e))).finally(() => setBusy(false)); };

  async function load(token: string, selectedId?: string) {
    const [nextStudies, account] = await Promise.all([
      validationRequest<Study[]>(token, '/studies'),
      validationRequest<Account>(token, '/session'),
    ]);
    setStudies(nextStudies); setSession({ token, account });
    if (account.roles.includes('researcher')) {
      setAccounts(await validationRequest<Account[]>(token, '/accounts'));
    }
    const chosen = nextStudies.find(s => s.study_id === selectedId) || nextStudies[0];
    if (chosen) await selectStudy(chosen.study_id, token, nextStudies);
  }

  async function selectStudy(id: string, token = session?.token, source = studies) {
    if (!token) return;
    const selected = source.find(s => s.study_id === id); if (!selected) return;
    const [rows, nextProgress] = await Promise.all([
      validationRequest<Case[]>(token, `/studies/${id}/cases`),
      validationRequest<any>(token, `/studies/${id}/progress`),
    ]);
    setStudyId(id); setCases(rows); setProgress(nextProgress); setCaseId(''); setComparison(null); setReport(null); setStep('setup');
  }

  async function refresh() {
    if (!session || !study) return;
    const [rows, nextProgress] = await Promise.all([
      validationRequest<Case[]>(session.token, `/studies/${study.study_id}/cases`),
      validationRequest<any>(session.token, `/studies/${study.study_id}/progress`),
    ]);
    setCases(rows); setProgress(nextProgress);
  }

  async function openComparison(id: string) {
    if (!study || !session) return;
    const [nextComparison, blob] = await Promise.all([
      request<Comparison>(`/studies/${study.study_id}/cases/${id}/comparison`),
      fetch(`${VALIDATION_API}/studies/${study.study_id}/cases/${id}/image`, { headers: validationAuth(session.token), cache: 'no-store' }).then(async response => { if (!response.ok) throw new Error('Case image could not be loaded.'); return response.blob(); }),
    ]);
    setCaseId(id); setComparison(nextComparison); setImage(URL.createObjectURL(blob));
  }

  async function runFrozenPrediction() {
    if (!study || !current) return;
    await request(`/studies/${study.study_id}/cases/${current.case_id}/predictions`, { method: 'POST' });
    await openComparison(current.case_id);
    await refresh();
  }

  useEffect(() => () => { if (image) URL.revokeObjectURL(image); }, [image]);

  const researcher = !!session?.account.roles.includes('researcher');
  const adjudicator = !!session?.account.roles.includes('adjudicator');
  const reviewer = !!session?.account.roles.includes('reviewer');
  const completedCases = useMemo(() => cases.filter(row => row.can_compare), [cases]);

  if (!session) return <main className="dv-shell ev-access-page"><header className="dv-header"><div><span className="eyebrow">MODEL EXPERT EVALUATION</span><h1>Open the frozen evaluation workflow</h1><p>Use the private researcher, reviewer, or adjudicator access code.</p></div><button onClick={onExit}>Back to workspace</button></header>{error && <p role="alert" className="dv-error">{error}</p>}<section className="dv-welcome"><label>Private access code<input type="password" value={code} autoComplete="off" onChange={e => setCode(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && code.trim() && !busy) run(async () => load(code.trim())); }} /></label><button className="dv-primary" disabled={!code.trim() || busy} onClick={() => run(async () => load(code.trim()))}>{busy ? 'Opening…' : 'Open evaluation workspace'}</button><p>Tokens are bearer credentials. Keep them private and do not paste them into study records.</p></section></main>;

  if (!study || !progress) return <main className="dv-shell ev-access-page"><header className="dv-header"><div><span className="eyebrow">MODEL EXPERT EVALUATION</span><h1>No assigned study</h1><p>Ask the researcher to assign this account to a frozen study.</p></div><button onClick={() => { setSession(null); setCode(''); }}>Sign out</button></header>{error && <p role="alert" className="dv-error">{error}</p>}</main>;

  const content = step === 'setup' ? <><ExpertStudyOverview study={study} progress={progress} researcher={researcher} reviewer={reviewer} adjudicator={adjudicator} reportGenerated={!!report} onContinue={setStep} /><details className="ev-study-details"><summary>Runbook gates</summary><p>Blind expert submissions must be complete before model release. Adjudication and explicit correspondence are required before final scoring.</p><p>Patient independence remains UNVERIFIED. Diagnosis, staging, grading, and progression accuracy are not evaluated by this workflow.</p></details></>
    : step === 'reviews' ? <ExpertStudyQuiz token={session.token} expertName={session.account.display_name || session.account.code} studies={[study]} onExit={() => setStep('setup')} />
    : step === 'cases' ? <><h2>Registered evaluation cases</h2>{researcher && <CaseSetup base={`/studies/${study.study_id}`} purpose={study.purpose} request={request} run={run} busy={busy} onCreated={async () => { await refresh(); }} />}{cases.map(row => <article className="ev-case-card" key={row.case_id}><strong>{row.case_id}</strong><span>{row.status} · {row.eligibility}</span>{researcher && <ExpertStudyCaseControls current={row} accounts={accounts} base={`/studies/${study.study_id}/cases/${row.case_id}`} request={request} run={run} reload={refresh} busy={busy} />} </article>)}</>
    : step === 'comparison' || step === 'adjudication' ? <><h2>{step === 'adjudication' ? 'Adjudication and correspondence' : 'Frozen model comparison'}</h2><p className="ev-notice">Experts submit their independent diagnosis first. The frozen model output is revealed only after the independent submissions are locked.</p><label>Completed case<select value={caseId} onChange={e => run(async () => openComparison(e.target.value))}><option value="">Select a submitted case</option>{completedCases.map(row => <option key={row.case_id} value={row.case_id}>{row.case_id} · {row.status}</option>)}</select></label>{comparison && current && <>{researcher && !comparison.prediction && <button className="ev-primary" disabled={busy} onClick={() => run(runFrozenPrediction)}>Run and freeze model output</button>}{!comparison.prediction && <p className="ev-blocked">Model output is not released yet. A researcher must run the frozen prediction after all assigned expert submissions are complete.</p>}<ExpertStudyComparison comparison={comparison} current={current} study={study} image={image} researcher={researcher} adjudicator={adjudicator} request={request} run={run} busy={busy} reload={async () => { await openComparison(current.case_id); await refresh(); }} /></>}</>
    : <>{!report ? <button className="ev-primary" onClick={() => run(async () => setReport(await request<Record<string, unknown>>(`/studies/${study.study_id}/report`)))}>Generate report</button> : <ExpertStudyReport data={report} study={study} />}</>;

  return <main className="dv-shell ev-workspace"><header className="dv-header"><div><span className="eyebrow">MODEL EXPERT EVALUATION</span><h1>{study.title}</h1><p>{session.account.display_name || session.account.code} · {study.study_id}</p></div><div><button disabled={busy} onClick={() => run(refresh)}>Refresh</button><button disabled={busy} onClick={() => { setSession(null); setStudies([]); setCases([]); setCode(''); }}>Sign out</button></div></header>{error && <p role="alert" className="dv-error">{error}</p>}<nav className="ev-stepper" aria-label="Evaluation workflow">{(['setup', 'cases', 'reviews', 'comparison', 'adjudication', 'report'] as StudyStep[]).map((item, index) => <button key={item} className={step === item ? 'active' : ''} onClick={() => setStep(item)}><span>{index + 1}</span>{item.replace('_', ' ')}</button>)}</nav><section className="ev-study-panel">{content}</section></main>;
}
