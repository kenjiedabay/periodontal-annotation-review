import { useState } from 'react';
import ExpertStudyQuiz from './ExpertStudyQuiz';
import { VALIDATION_API, validationRequest, type Study } from './expertValidation';
import './ExpertStudyWorkspace.css';
import '../../components/DatasetValidationQueue.css';

/**
 * Expert Study Workspace
 */

type NameSession = { reviewer_code: string; display_name: string };

export default function ExpertStudyWorkspace({ onExit }: { onExit: () => void }) {
  const [name, setName] = useState('');
  const [token, setToken] = useState('');
  const [expertName, setExpertName] = useState('');
  const [studies, setStudies] = useState<Study[]>([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function enter() {
    setBusy(true); setError('');
    try {
      const response = await fetch(VALIDATION_API + '/name-session', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name.trim() }), cache: 'no-store',
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || 'Expert name could not be opened');
      const identity = 'local:' + (result as NameSession).reviewer_code;
      setStudies(await validationRequest<Study[]>(identity, '/studies'));
      setExpertName((result as NameSession).display_name); setToken(identity);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  if (token) return <ExpertStudyQuiz token={token} expertName={expertName} studies={studies} onExit={() => { setToken(''); setExpertName(''); setStudies([]); }} />;

  return <main className="dv-shell ev-access-page">
    <header className="dv-header"><div><span className="eyebrow">EXPERT DATASET VALIDATION</span><h1>Start or resume your validation</h1><p>Enter your name to open your validation queue.</p></div><button onClick={onExit}>Back to workspace</button></header>
    {error && <p role="alert" className="dv-error">{error}</p>}
    <section className="dv-welcome">
      <label>Expert name<input aria-label="Expert name" value={name} onChange={event => setName(event.target.value)} placeholder="Enter your full expert name" autoComplete="name" onKeyDown={event => { if (event.key === 'Enter' && name.trim().length >= 2 && !busy) void enter(); }} /></label>
      <button className="dv-primary" disabled={busy || name.trim().length < 2} onClick={() => void enter()}>{busy ? 'Loading queue...' : 'Open my validation queue'}</button>
      <p>Your name creates or resumes a self-reported local reviewer record. No password, access code, or prior name configuration is required.</p>
    </section>
  </main>;
}
