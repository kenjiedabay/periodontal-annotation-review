import { useState } from 'react';
import PeriapicalExpertReview from './PeriapicalExpertReview';
import GingivitisExpertReview from './GingivitisExpertReview';
import { validationRequest, type Account, type Study } from './expertValidation';
import './ExpertStudyWorkspace.css';

/** Minimal reviewer flow: image/diagnosis first, then model output. */
export default function SimpleModelExpertReview({ onExit }: { onExit: () => void }) {
  const [code, setCode] = useState('');
  const [session, setSession] = useState<{ token: string; account: Account; study: Study; gingivitisStudy: Study } | null>(null);
  const [imageSet, setImageSet] = useState<'perio' | 'gingivitis'>('perio');
  const [error, setError] = useState(''); const [busy, setBusy] = useState(false);
  async function enter() {
    setBusy(true); setError('');
    try {
      const account = await validationRequest<Account>(code.trim(), '/session');
      if (!account.roles.includes('reviewer')) throw new Error('Use a reviewer access code for this workflow.');
      const studies = await validationRequest<Study[]>(code.trim(), '/studies');
      const study = studies.find(item => item.title === 'Periodontal model expert evaluation v1') || studies.find(item => item.model === 'maskrcnn_perio_kpt');
      const gingivitisStudy = studies.find(item => item.title === 'Gingivitis model expert evaluation v1');
      if (!study || !gingivitisStudy) throw new Error('Both periapical and gingivitis evaluation studies must be assigned to this reviewer account.');
      setSession({ token: code.trim(), account, study, gingivitisStudy });
    } catch (reason) { setError(reason instanceof Error ? reason.message : String(reason)); }
    finally { setBusy(false); }
  }
  if (session) return <div className="model-evaluation-combined">{imageSet === 'perio' ? <PeriapicalExpertReview token={session.token} accountName={session.account.display_name || session.account.code} study={session.study} imageSet={imageSet} onImageSetChange={setImageSet} onExit={() => setSession(null)} /> : <GingivitisExpertReview token={session.token} accountName={session.account.display_name || session.account.code} study={session.gingivitisStudy} imageSet={imageSet} onImageSetChange={setImageSet} onExit={() => setSession(null)} />}</div>;
  return <main className="dv-shell ev-access-page"><header className="dv-header"><div><span className="eyebrow">MODEL EXPERT EVALUATION</span><h1>Review one image at a time</h1><p>Diagnose the original image first. The frozen model output appears only after you submit.</p></div><button onClick={onExit}>Back to workspace</button></header>{error && <p role="alert" className="dv-error">{error}</p>}<section className="dv-welcome"><label>Private reviewer access code<input type="password" value={code} autoComplete="off" onChange={e => setCode(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && code.trim() && !busy) void enter(); }} /></label><button className="dv-primary" disabled={!code.trim() || busy} onClick={() => void enter()}>{busy ? 'Opening…' : 'Start expert review'}</button><p>No questionnaire is collected in this workflow.</p></section></main>;
}
