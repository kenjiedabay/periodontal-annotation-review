import type { Study, StudyProgress } from './expertValidation';

/**
 * Expert Study Overview
 */

export const historicalNotice = 'This is a historical-image expert-reference pilot. It is not an independent final validation study, and its images must not be represented as a pristine, previously unseen test set.';
export const purposeName = (purpose: string) => ({ historical_image_expert_reference_review: 'Historical expert-reference pilot', independent_final: 'Independent final evaluation', development: 'Development review' }[purpose] || purpose);
export type StudyStep = 'setup' | 'cases' | 'reviews' | 'comparison' | 'adjudication' | 'report';
type Status = 'Not started' | 'In progress' | 'Blocked' | 'Complete';

export default function ExpertStudyOverview({ study, progress, researcher, reviewer, adjudicator, reportGenerated, onContinue }: { reportGenerated: boolean; study: Study; progress: StudyProgress; researcher: boolean; reviewer: boolean; adjudicator: boolean; onContinue: (step: StudyStep) => void }) {
  const c = progress.counts; const required = !!study.protocol.require_adjudication_before_scoring;
  const reviewDone = c.unique_images > 0 && c.submitted_assignments === c.expected_assignments;
  const steps: { id: StudyStep; title: string; status: Status; detail: string; action: string; enabled: boolean }[] = [
    { id: 'setup', title: 'Study Setup', status: 'Complete', detail: 'Protocol, reviewer assignments and model identity recorded at study creation.', action: 'View frozen protocol', enabled: true },
    { id: 'cases', title: 'Cases', status: !c.unique_images ? 'Not started' : c.unresolved_cases ? 'Blocked' : 'Complete', detail: `${c.unique_images} unique images registered; ${c.unresolved_cases} need eligibility resolution. This is the registered set, not a target-count confirmation.`, action: researcher ? 'Inspect or register cases' : 'View assigned cases', enabled: true },
    { id: 'reviews', title: 'Independent Reviews', status: !c.unique_images ? 'Blocked' : reviewDone ? 'Complete' : c.submitted_assignments ? 'In progress' : 'Not started', detail: `${c.submitted_assignments} of ${c.expected_assignments} assignments submitted. Drafts do not count as submissions.`, action: reviewer ? 'Continue my review' : 'View review progress', enabled: c.unique_images > 0 },
    { id: 'comparison', title: 'Model Comparison', status: !c.completed_review_cases ? 'Blocked' : c.missing_predictions || c.missing_correspondence || c.stale_correspondence ? 'In progress' : c.predictions ? 'Complete' : 'Not started', detail: `${c.predictions} frozen predictions; ${c.missing_predictions} eligible/assessable cases without predictions; ${c.missing_correspondence} without correspondence; ${c.stale_correspondence} stale matches. Only submitted cases can be opened.`, action: researcher ? 'Continue model comparison' : 'Open released case', enabled: c.completed_review_cases > 0 },
    { id: 'adjudication', title: 'Adjudication', status: !c.completed_review_cases ? 'Blocked' : c.unresolved_discrepancies ? 'Blocked' : c.awaiting_adjudication ? (c.adjudicated_cases ? 'In progress' : 'Not started') : 'Complete', detail: `${c.awaiting_adjudication} eligible cases awaiting adjudication; ${c.unresolved_discrepancies} unresolved discrepancies. ${required ? 'Required before model scoring.' : 'Optional under this study’s reference policy.'}`, action: adjudicator ? 'Continue adjudication' : 'View adjudication progress', enabled: c.completed_review_cases > 0 },
    { id: 'report', title: 'Report', status: !progress.protocol_allows_scoring || !progress.has_evaluation_cases ? 'Blocked' : reportGenerated ? 'Complete' : 'Not started', detail: 'Generate a current report on demand. Missing or incompatible outputs remain unavailable; no saved report is assumed.', action: 'Open report and export', enabled: researcher },
  ];
  const next = !c.unique_images ? steps[1] : reviewer && c.own_submitted < c.unique_images ? steps[2] : adjudicator && (c.awaiting_adjudication || c.unresolved_discrepancies) ? steps[4] : researcher && (c.missing_predictions || c.stale_correspondence || c.missing_correspondence) && c.completed_review_cases ? steps[3] : !reviewDone ? steps[2] : required && (c.awaiting_adjudication || c.unresolved_discrepancies) ? steps[4] : steps[5];
  return <section className="ev-overview" aria-label="Study overview">
    <div className="ev-overview-title"><div><span className="eyebrow">{purposeName(study.purpose)}</span><h2>{study.title}</h2><small className="ev-case-id">{study.study_id}</small></div><span className="ev-badge">{!c.unique_images ? 'Awaiting cases' : !progress.protocol_allows_scoring ? 'Scoring blocked' : 'Protocol gate satisfied'}</span></div>
    {study.purpose === 'historical_image_expert_reference_review' && <p className="ev-notice">{historicalNotice}</p>}
    <dl className="ev-summary-grid">{[
      ['Unique images', c.unique_images], ['Expected assignments', c.expected_assignments], ['Submitted assignments', c.submitted_assignments],
      ['Awaiting adjudication', c.awaiting_adjudication], ['Unassessable cases', c.unassessable_cases], ['Excluded cases', c.excluded_cases],
    ].map(([label, amount]) => <div key={label}><dt>{label}</dt><dd>{amount}</dd></div>)}</dl>
    <p className={!progress.protocol_allows_scoring ? 'ev-blocked' : 'ev-notice'} role="status"><strong>Model scoring: </strong>{progress.scoring_message}</p>
    {!!progress.scoring_blockers.length && <details><summary>Outstanding scoring requirements ({progress.scoring_blockers.length} cases)</summary><ul>{progress.scoring_blockers.map(b => <li key={b.case_id}><span className="ev-case-id">{b.case_id}</span>: {b.reasons.join('; ')}</li>)}</ul></details>}
    <div className="ev-next"><div><strong>Next: {next.title}</strong><p>{next.detail}</p></div>{next.enabled && <button className="ev-primary" onClick={() => onContinue(next.id)}>{next.action}</button>}</div>
    <ol className="ev-stepper" aria-label="Study workflow">{steps.map((step, index) => <li key={step.id}>
      <span className="ev-step-number">{index + 1}</span><h3>{step.title}</h3><span className={`ev-badge ${step.status === 'Blocked' ? 'ev-badge-blocked' : ''}`}>{step.status}</span><p>{step.detail}</p><button disabled={!step.enabled} onClick={() => onContinue(step.id)}>{step.action}</button>
    </li>)}</ol>
    <details><summary>Frozen model and checkpoint identity</summary><p>{study.model === 'maskrcnn_perio_kpt' ? 'Mask R-CNN + Perio-KPT landmarks' : 'Mask R-CNN tooth instances'}</p>{Object.entries(study.checkpoint_identities || {}).map(([key, checkpoint]) => <p key={key}><strong>{key}: {checkpoint.identifier}</strong><code className="ev-hash">SHA-256 {checkpoint.sha256}</code></p>)}{!study.checkpoint_identities && <p>Checkpoint identity not supplied by this study record.</p>}</details>
    <small>Progress refreshed {new Date(progress.generated_at).toLocaleString()}. Refresh case status after another expert saves work. Patient independence remains UNVERIFIED.</small>
  </section>;
}
