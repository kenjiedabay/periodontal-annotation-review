import { useEffect, useState } from 'react';
import { getSyntheticProgression } from '../lib/annotations';
import type { SyntheticProgressionResponse } from '../types';

export default function SyntheticProgressionPanel({ candidateRbl, onReviewedBaselineChange }: { candidateRbl: number | null; onReviewedBaselineChange?: (value: number | null) => void }) {
  const [baseline, setBaseline] = useState(candidateRbl === null ? '' : candidateRbl.toFixed(1));
  const [scenario, setScenario] = useState<'stable' | 'slow_change' | 'faster_change'>('slow_change');
  const [reviewed, setReviewed] = useState(false);
  const [result, setResult] = useState<SyntheticProgressionResponse | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setBaseline(candidateRbl === null ? '' : candidateRbl.toFixed(1));
    setReviewed(false);
    setResult(null);
    setError('');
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
      setResult(await getSyntheticProgression({ baseline_rbl_percent: numericBaseline, scenario, baseline_validation: 'reviewed_for_simulation' }));
    } catch (reason) {
      setResult(null);
      setError(reason instanceof Error ? reason.message : 'The synthetic simulation could not run.');
    } finally {
      setLoading(false);
    }
  }

  return <section className="experimental-rbl-card" aria-labelledby="synthetic-progression-title">
    <span className="eyebrow">SYNTHETIC TRAJECTORY DEMO</span>
    <h3 id="synthetic-progression-title">Simulated 60-month RBL</h3>
    {candidateRbl === null ? <p>NOT_ASSESSABLE: the image did not produce an acceptable RBL candidate, so no simulation can be initialized.</p> : <>
      <p>Baseline is prefilled from the acceptable image-derived RBL estimate. Review or edit it before running the simulation.</p>
      <div className="clinical-measurement-fields">
        <label><span>Reviewed worst-site RBL</span><span className="measurement-input"><input type="number" min="0" max="100" step="0.1" inputMode="decimal" value={baseline} onChange={event => updateBaseline(event.target.value)} aria-label="Reviewed worst-site RBL percentage"/><b>%</b></span></label>
        <label><span>Simulated scenario</span><select value={scenario} onChange={event => setScenario(event.target.value as typeof scenario)}><option value="stable">Stable</option><option value="slow_change">Slow change</option><option value="faster_change">Faster change</option></select></label>
      </div>
      <label className="layer-toggle"><input type="checkbox" checked={reviewed} onChange={event => updateReviewed(event.target.checked)} />I reviewed this worst-site RBL for a simulation. This is not clinical progression validation.</label>
      <button className="secondary-btn" type="button" disabled={!validBaseline || !reviewed || loading} onClick={runSimulation}>{loading ? 'Running simulation...' : 'Run synthetic trajectory'}</button>
      {!validBaseline && baseline !== '' && <p className="save-error">Enter a baseline between 0% and 100%.</p>}
      {error && <p className="save-error">{error}</p>}
      {result && <div className="clinical-context-summary"><strong>SIMULATED — {result.simulated_rbl_percent_at_horizon.toFixed(1)}% at 60 months</strong><p>Change from reviewed baseline: {result.simulated_change_percentage_points >= 0 ? '+' : ''}{result.simulated_change_percentage_points.toFixed(1)} percentage points · scenario: {result.scenario.replace('_', ' ')}.</p><p>{result.disclaimer}</p><p>Clinical progression prediction: {result.clinical_progression_prediction}</p></div>}
    </>}
  </section>;
}
