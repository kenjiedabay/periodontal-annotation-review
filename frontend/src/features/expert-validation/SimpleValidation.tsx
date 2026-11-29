import { useState } from 'react';
import SimpleReview from './SimpleReview';
import { VALIDATION_API, validationRequest, type Account, type Case, type Review, type Study } from './expertValidation';
import { CATEGORY_NAMES, isCategory, type Category } from './simpleValidationLogic';
import './SimpleValidation.css';

/**
 * Simplified expert validation: authenticate, pick an image from one flat queue, and review it in three steps.
 * Drop-in replacement for ExpertStudyWorkspace (same `onExit` prop, same backend endpoints).
 */

type Item = { study: Study; category: Category; row: Case };
type Session = { token: string; name: string };
const keyOf = (i: Item) => `${i.study.study_id}:${i.row.case_id}`;
const isDone = (i: Item) => i.row.own_latest?.decision === 'submitted';
const statusOf = (i: Item) => (isDone(i) ? 'Submitted' : i.row.own_latest ? 'In progress' : 'Not started');
const imageLabel = (position: number, total: number) => `Image ${String(position + 1).padStart(String(total).length, '0')}`;

export default function SimpleValidation({ onExit }: { onExit: () => void }) {
  const [accessMethod, setAccessMethod] = useState<'remote' | 'local'>(() => ['127.0.0.1', 'localhost', '::1'].includes(window.location.hostname) ? 'local' : 'remote');
  const [name, setName] = useState('');
  const [accessCode, setAccessCode] = useState('');
  const [session, setSession] = useState<Session | null>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [activeKey, setActiveKey] = useState('');
  const [status, setStatus] = useState<'all' | 'pending' | 'submitted'>('pending');
  const [category, setCategory] = useState<'all' | Category>('all');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function loadItems(token: string): Promise<Item[]> {
    const studies = await validationRequest<Study[]>(token, '/studies');
    const lists = await Promise.all(studies.map(async study => (await validationRequest<Case[]>(token, `/studies/${study.study_id}/cases`)).map(row => ({ study, row, category: row.dataset_category || '' }))));
    return lists.flat().filter((x): x is Item => isCategory(x.category));
  }

  async function openSession(token: string, displayName: string) {
    setItems(await loadItems(token));
    setSession({ token, name: displayName });
  }

  async function startLocal() {
    setBusy(true); setError('');
    try {
      const response = await fetch(VALIDATION_API + '/name-session', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: name.trim() }), cache: 'no-store' });
      const result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Your name could not be opened.');
      const token = 'local:' + result.reviewer_code;
      await openSession(token, result.display_name);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }

  async function startRemote() {
    setBusy(true); setError('');
    try {
      const token = accessCode.trim();
      const account = await validationRequest<Account>(token, '/session');
      if (!account.roles.includes('reviewer')) throw new Error('This access code is not authorized for expert review.');
      await openSession(token, account.display_name || account.code);
      setAccessCode('');
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }

  async function refresh() {
    if (!session) return;
    setBusy(true); setError('');
    try { setItems(await loadItems(session.token)); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }

  function handleSaved(target: Item, review: Review, decision: 'draft' | 'submitted') {
    const updated = items.map(i => keyOf(i) === keyOf(target) ? { ...i, row: { ...i.row, own_latest: review, own_history: [...i.row.own_history, review] } } : i);
    setItems(updated);
    if (decision === 'draft') { setNotice('Draft saved.'); return; }
    const next = updated.find(i => !isDone(i) && i.category === target.category) || updated.find(i => !isDone(i));
    setNotice(next ? 'Review submitted. Here is your next image.' : 'Review submitted. You have finished every assigned image.');
    setActiveKey(next ? keyOf(next) : '');
  }

  if (!session) return <main className="sv sv-shell sv-signin">
    <header className="sv-header"><div><h1>Start or resume your validation</h1><p>Use the private access code supplied by the study operator.</p></div><button onClick={onExit}>Back to workspace</button></header>
    {error && <p className="sv-error" role="alert">{error}</p>}
    <section className="sv-card">
      <div className="sv-access-method" role="group" aria-label="Access method">
        <button className={accessMethod === 'remote' ? 'on' : ''} onClick={() => { setAccessMethod('remote'); setError(''); }}>Remote expert</button>
        <button className={accessMethod === 'local' ? 'on' : ''} onClick={() => { setAccessMethod('local'); setError(''); }}>On this computer</button>
      </div>
      {accessMethod === 'remote' ? <>
        <label>Private access code<input type="password" value={accessCode} autoComplete="off" spellCheck={false} placeholder="Paste the access code" onChange={e => setAccessCode(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && accessCode.trim() && !busy) void startRemote(); }} /></label>
        <button className="sv-primary" disabled={busy || !accessCode.trim()} onClick={() => void startRemote()}>{busy ? 'Opening…' : 'Open my validation queue'}</button>
        <p className="sv-hint">The code identifies your expert account. Keep it private; responses are saved to the study operator's backend, not to this device.</p>
      </> : <>
        <label>Expert name<input value={name} autoComplete="name" placeholder="Your full name" onChange={e => setName(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && name.trim().length >= 2 && !busy) void startLocal(); }} /></label>
        <button className="sv-primary" disabled={busy || name.trim().length < 2} onClick={() => void startLocal()}>{busy ? 'Opening…' : 'Open my validation queue'}</button>
        <p className="sv-hint">Name-only access is restricted to a browser running on the study operator's computer.</p>
      </>}
    </section>
  </main>;

  const active = items.find(i => keyOf(i) === activeKey);
  if (active) return <main className="sv sv-shell">
    <SimpleReview key={keyOf(active)} token={session.token} study={active.study} category={active.category} row={active.row} index={items.indexOf(active)} total={items.length} notice={notice} onSaved={(review, decision) => handleSaved(active, review, decision)} onExit={() => { setActiveKey(''); setNotice(''); }} />
  </main>;

  const done = items.filter(isDone).length;
  const categories = [...new Set(items.map(i => i.category))];
  const visible = items.filter(i => (category === 'all' || i.category === category) && (status === 'all' || (status === 'pending' ? !isDone(i) : isDone(i))));
  const nextPending = items.find(i => !isDone(i));

  return <main className="sv sv-shell">
    <header className="sv-header"><div><h1>Your validation queue</h1><p>{session.name}</p></div><button onClick={() => { setSession(null); setItems([]); setNotice(''); }}>Switch expert</button></header>
    {error && <p className="sv-error" role="alert">{error}</p>}
    {notice && <p className="sv-ok" role="status">{notice}</p>}
    <section className="sv-card sv-progress">
      <div><strong>{done} of {items.length}</strong> images submitted<progress value={done} max={items.length || 1} /></div>
      <button className="sv-primary" disabled={!nextPending} onClick={() => { setNotice(''); nextPending && setActiveKey(keyOf(nextPending)); }}>{done === items.length && items.length ? 'All done' : done ? 'Continue with next image' : 'Start first image'}</button>
    </section>
    <div className="sv-filters">
      {categories.length > 1 && <label>Dataset<select value={category} onChange={e => setCategory(e.target.value as typeof category)}><option value="all">All datasets</option>{categories.map(c => <option key={c} value={c}>{CATEGORY_NAMES[c]}</option>)}</select></label>}
      <label>Show<select value={status} onChange={e => setStatus(e.target.value as typeof status)}><option value="pending">Still to do</option><option value="submitted">Submitted</option><option value="all">Everything</option></select></label>
      <button disabled={busy} onClick={() => void refresh()}>Refresh</button>
    </div>
    {!items.length && !busy && <p className="sv-empty">No validation images are available yet. Ask the researcher to load the validation dataset.</p>}
    {!!items.length && !visible.length && <p className="sv-empty">Nothing matches this filter.</p>}
    <ul className="sv-queue">{visible.map(i => <li key={keyOf(i)}><button onClick={() => { setNotice(''); setActiveKey(keyOf(i)); }}>
      <div><strong>{imageLabel(items.indexOf(i), items.length)}</strong><small>{CATEGORY_NAMES[i.category]}</small></div>
      <span className={`sv-badge ${isDone(i) ? 'sv-badge-done' : ''}`}>{statusOf(i)}</span>
    </button></li>)}</ul>
  </main>;
}
