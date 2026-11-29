import type { Study } from './expertValidation';
import { purposeName, historicalNotice } from './ExpertStudyOverview';

/**
 * Expert Study Report
 */

type Report = {
  study_id: string; purpose: string; generated_at: string; scoring_status?: string;
  scoring_blockers?: { case_id: string; reasons: string[] }[];
  denominators: Record<string, number | boolean>; source_provenance?: Record<string, unknown>[];
  model: Record<string, { identifier: string; sha256: string }>; protocol: Record<string, unknown>; reference_policy: string;
  reference_versions: { case_id: string; record_id: string }[];
  exclusions_and_uncertainty: { cases: { case_id: string; reasons: string[] }[]; reference_surface_states: Record<string, number> };
  limitations: string[];
  ai_vs_expert: { quantitative: Record<string, Record<string, unknown>>; categorical: Record<string, { status: string; n: number; excluded: number; reason: string }> };
  inter_expert: { status: string; pairwise: { component: string; reviewers: string[]; n: number; excluded: number; accuracy: number | null; cohen_kappa: number | null }[] };
};
const show = (x: unknown): string => x === undefined || x === null ? 'NOT AVAILABLE' : typeof x === 'number' ? Number(x.toFixed(4)).toString() : typeof x === 'object' ? JSON.stringify(x) : String(x);
const caption = (x: string) => x.replace(/_/g, ' ');

export default function ExpertStudyReport({ data, study }: { data: Record<string, unknown>; study?: Study }) {
  const report = data as unknown as Report; const blocked = report.scoring_status === 'BLOCKED';
  const c = report.denominators;
  const counts = (keys: string[]) => <dl className="ev-summary-grid">{keys.map(key => <div key={key}><dt>{caption(key)}</dt><dd>{show(c[key])}</dd></div>)}</dl>;
  return <article className="ev-report" aria-label="Study evaluation report">
    <header><div><span className="eyebrow">EVALUATION REPORT</span><h2>{study?.title || 'Expert-reference evaluation'}</h2><p>{purposeName(report.purpose)} · Generated {new Date(report.generated_at).toLocaleString()}</p></div><span className="ev-badge">{blocked ? 'Scoring blocked' : 'See metric-specific eligibility'}</span></header>
    {report.purpose === 'historical_image_expert_reference_review' && <p className="ev-notice">{historicalNotice}</p>}
    <section><h3>1. Study identity and protocol</h3><p className="ev-case-id">{report.study_id}</p><p>Protocol version: {show(report.protocol.version)} · Approval recorded by: {show(report.protocol.approved_by)}</p><p>Approval reference: {show(report.protocol.approval_reference)}</p><details><summary>Approved instructions</summary><p>{show(report.protocol.instructions)}</p></details></section>
    <section><h3>2. Dataset provenance and original partitions</h3>{report.source_provenance?.length ? <div className="ev-scroll"><table><thead><tr><th>Case / dataset</th><th>Original partition</th><th>Recorded split</th><th>Source reference</th></tr></thead><tbody>{report.source_provenance.map((r, i) => <tr key={i}><td>{show(r.case_id)}<br />{show(r.dataset_code)}</td><td>{show(r.original_partition)}</td><td>{show(r.split)}</td><td>{show(r.provenance_reference)}</td></tr>)}</tbody></table></div> : <p>No source provenance supplied in this report.</p>}</section>
    <section><h3>3. Model and checkpoint identity</h3>{Object.entries(report.model || {}).map(([key, item]) => <p key={key}><strong>{caption(key)}: {item.identifier}</strong><code className="ev-hash">SHA-256 {item.sha256}</code></p>)}</section>
    <section><h3>4. Unique images and review assignments</h3>{counts(['unique_images', 'expected_review_assignments', 'submitted_review_assignments'])}<p>Assignments count reviewers working on images. They are not additional images or patients.</p></section>
    <section><h3>5. Independent-review completion</h3>{counts(['incomplete_cases', 'eligible_reviewed_cases'])}<p>{report.inter_expert.status}</p><h4>Inter-expert agreement</h4>{report.inter_expert.pairwise.length ? <div className="ev-scroll"><table><thead><tr><th>Component / raters</th><th>Pairs / excluded</th><th>Observed agreement</th><th>Cohen’s kappa</th></tr></thead><tbody>{report.inter_expert.pairwise.map((r, i) => <tr key={i}><td>{r.component} · {r.reviewers.join(' / ')}</td><td>{r.n} / {r.excluded}</td><td>{show(r.accuracy)}</td><td>{show(r.cohen_kappa)}</td></tr>)}</tbody></table></div> : <p>No eligible paired categorical agreement results available.</p>}</section>
    <section><h3>6. Adjudication and reference status</h3><p>{report.reference_policy}</p>{counts(['adjudicated_cases', 'unresolved_discrepancies'])}{blocked && <div className="ev-blocked"><strong>BLOCKED</strong><p>Numerical model scores are withheld until the configured requirements are satisfied.</p><ul>{report.scoring_blockers?.map(b => <li key={b.case_id}>{b.case_id}: {b.reasons.join('; ')}</li>)}</ul></div>}<details><summary>Reference versions used</summary>{report.reference_versions.map(r => <p key={r.case_id} className="ev-case-id">{r.case_id}: {r.record_id}</p>)}{!report.reference_versions.length && <p>No eligible reference versions.</p>}</details></section>
    <section><h3>7. Exclusions and unassessable cases</h3>{counts(['excluded_cases', 'unassessable_cases', 'unresolved_eligibility_cases'])}<ul>{report.exclusions_and_uncertainty.cases.map(r => <li key={r.case_id}>{r.case_id}: {r.reasons.join('; ')}</li>)}</ul><p>Reference surface states: {show(report.exclusions_and_uncertainty.reference_surface_states)}</p></section>
    <section><h3>8. Exposure-screen history</h3>{report.source_provenance?.length ? <div className="ev-scroll"><table><thead><tr><th>Case</th><th>Recorded exposure history</th><th>Exposure screen</th></tr></thead><tbody>{report.source_provenance.map((r, i) => <tr key={i}><td>{show(r.case_id)}</td><td>{show(r.known_exposure_history)}</td><td>{show(r.exposure_screen)}</td></tr>)}</tbody></table></div> : <p>No exposure records supplied.</p>}<p>Patient independence: <strong>UNVERIFIED</strong>. Supplied grouping is not proof of patient independence.</p></section>
    <section><h3>9. Supported evaluation metrics</h3><h4>AI versus expert geometry</h4>{blocked ? <p>NOT AVAILABLE — model scoring is blocked. Review progress and independent agreement remain available above.</p> : <div className="ev-scroll"><table><thead><tr><th>Component</th><th>Eligible / attempted</th><th>Excluded</th><th>Metric</th><th>Value / unit</th></tr></thead><tbody>{Object.entries(report.ai_vs_expert.quantitative).flatMap(([component, row]) => ['mae', 'rmse', 'bias', 'mean_euclidean_error_px', 'mean_error_mm', 'mean_dice', 'mean_iou'].filter(k => k in row).map(k => <tr key={`${component}-${k}`}><td>{caption(component)}</td><td>{show(row.n)} / {show(row.attempted)}</td><td>{show(row.excluded)}</td><td>{caption(k)}</td><td>{show(row[k])}<small>{show(row.unit)}</small></td></tr>))}</tbody></table></div>}
      <details><summary>Metric prerequisites, exclusions and reported intervals</summary>{Object.entries(report.ai_vs_expert.quantitative).map(([key, row]) => <div key={key}><h4>{caption(key)}</h4><p>Exclusions: {show(row.exclusion_reasons)}</p>{Object.entries(row).filter(([k]) => k.endsWith('_ci')).map(([k, v]) => <p key={k}>{caption(k)}: {blocked ? 'NOT AVAILABLE — scoring blocked' : show(v)}</p>)}</div>)}</details>
      <h4>Categorical model outputs</h4>{Object.entries(report.ai_vs_expert.categorical).map(([k, v]) => <p key={k}><strong>{caption(k)}: {v.status}</strong> · {v.reason}</p>)}</section>
    <section><h3>10. Study limitations</h3><p>Clinical validation: <strong>false</strong>. This pilot does not evaluate MGI, BRAR grading, clinical diagnosis/staging or future disease progression.</p><ul>{report.limitations.map(item => <li key={item}>{item}</li>)}</ul></section>
    <details><summary>Full report, confidence intervals, exclusions and provenance</summary><pre>{JSON.stringify(data, null, 2)}</pre></details>
  </article>;
}
