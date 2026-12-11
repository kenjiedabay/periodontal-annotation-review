import { useEffect, useState } from 'react';
import { getSyntheticFollowup, getSyntheticProgression } from '../lib/annotations';
import type { SyntheticProgressionResponse } from '../types';

export default function SyntheticProgressionPanel({ candidateRbl, imageFile, onReviewedBaselineChange }: { candidateRbl: number | null; imageFile?: File; onReviewedBaselineChange?: (value: number | null) => void }) {
  const [baseline, setBaseline] = useState(candidateRbl === null ? '' : candidateRbl.toFixed(1));
  const [scenario, setScenario] = useState<'stable' | 'slow_change' | 'faster_change'>('slow_change');
  const [reviewed, setReviewed] = useState(false);
  const [result, setResult] = useState<SyntheticProgressionResponse | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [projection, setProjection] = useState<{image_data_url:string; disclaimer:string}|null>(null);

  useEffect(() => {
    setBaseline(candidateRbl === null ? '' : candidateRbl.toFixed(1));
    setReviewed(false);
    setResult(null);
    setError('');
    setProjection(null);
    onReviewedBaselineChange?.(null);
  }, [candidateRbl]);

  const numericBaseline = Number(baseline);
  const validBaseline = Number.isFinite(numericBaseline) && numericBaseline >= 0 && numericBaseline <= 100;

  function updateBaseline(value: string) {
    setBaseline(value);
    setReviewed(false);
    setResult(null);
    onReviewedBaselineChange?.(null);
  }

  function updateReviewed(value: boolean) {
    setReviewed(value);
    setResult(null);
    onReviewedBaselineChange?.(value && validBaseline ? numericBaseline : null);
  }

  async function runSimulation() {
    if (!validBaseline || !reviewed) return;
    setLoading(true);
    setError('');
    try {
      const trajectory = await getSyntheticProgression({ baseline_rbl_percent: numericBaseline, scenario, baseline_validation: 'reviewed_for_simulation' });
      setResult(trajectory);
      if (imageFile) setProjection(await getSyntheticFollowup(imageFile, scenario));
    } catch (reason) {
      setResult(null);
      setError(reason instanceof Error ? reason.message : 'The synthetic simulation could not run.');
    } finally {
      setLoading(false);
    }
  }

  return <section className="experimental-rbl-card" aria-labelledby="synthetic-progression-title">
    <span className="eyebrow">PROJECTED SYNTHETIC SCENARIO — LEFT UNTREATED</span>
    <h3 id="synthetic-progression-title">Projected 60-month RBL scenario</h3>
    {candidateRbl === null ? <p>NOT_ASSESSABLE: the image did not produce an acceptable RBL candidate, so no simulation can be initialized.</p> : <>
      <p>Baseline is prefilled from the acceptable image-derived RBL estimate. Review or edit it, then select an illustrative untreated scenario. This is not a patient-specific forecast.</p>
      <div className="clinical-measurement-fields">
        <label><span>Reviewed worst-site RBL</span><span className="measurement-input"><input type="number" min="0" max="100" step="0.1" inputMode="decimal" value={baseline} onChange={event => updateBaseline(event.target.value)} aria-label="Reviewed worst-site RBL percentage"/><b>%</b></span></label>
        <label><span>Selected untreated scenario</span><select value={scenario} onChange={event => setScenario(event.target.value as typeof scenario)}><option value="stable">Stable synthetic scenario</option><option value="slow_change">Slow-change synthetic scenario</option><option value="faster_change">Faster-change synthetic scenario</option></select></label>
      </div>
      <label className="layer-toggle"><input type="checkbox" checked={reviewed} onChange={event => updateReviewed(event.target.checked)} />I reviewed this worst-site RBL for a projected synthetic scenario. This is not clinical progression validation.</label>
      <button className="secondary-btn" type="button" disabled={!validBaseline || !reviewed || loading} onClick={runSimulation}>{loading ? 'Running projected scenario...' : 'Project synthetic scenario'}</button>
      {!validBaseline && baseline !== '' && <p className="save-error">Enter a baseline between 0% and 100%.</p>}
      {error && <p className="save-error">{error}</p>}
      {result && <div className="clinical-context-summary"><strong>PROJECTED SYNTHETIC SCENARIO — LEFT UNTREATED: {result.simulated_rbl_percent_at_horizon.toFixed(1)}% at 60 months</strong><p>Illustrative change from reviewed baseline: {result.simulated_change_percentage_points >= 0 ? '+' : ''}{result.simulated_change_percentage_points.toFixed(1)} percentage points · selected scenario: {result.scenario.replace('_', ' ')}.</p><p>Illustrative simulated projection based on the selected untreated scenario. Not a patient-specific forecast, prognosis, or treatment recommendation.</p><p>{result.disclaimer}</p><p>Clinical progression prediction: {result.clinical_progression_prediction}</p></div>}
      {projection && <div className="clinical-context-summary"><strong>PROJECTED SYNTHETIC SCENARIO — LEFT UNTREATED</strong><img src={projection.image_data_url} alt="Projected synthetic follow-up radiograph" style={{width:'100%',marginTop:10}}/><p>{projection.disclaimer}</p></div>}
    </>}
  </section>;
}
