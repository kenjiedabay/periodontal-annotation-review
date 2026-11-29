import {useEffect, useState} from 'react';
import {Caveats, Explain, Meter, OrdinalScale, ProbabilityBars, ResultHero, Stat, type Tone} from './result/ResultKit';
import {BrarPipelineReport} from './PipelineReport';
import {Understanding, plainBrar} from './result/Plain';

const API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8000';
type Result = {model_status: string; model_error?: string; model_version?: string; input?: {width: number; height: number}; prediction?: {level: number; confidence: number; probabilities: Record<string, number>}; limitations?: string[]};
const STEPS = [
  {key: 'l1', name: 'Level 1', hint: 'Lowest of three'},
  {key: 'l2', name: 'Level 2', hint: 'Intermediate'},
  {key: 'l3', name: 'Level 3', hint: 'Highest of three'},
];

export default function BrarPreviewPanel({imageId, imageFile, onBack}: {imageId: string; imageFile: File; onBack: () => void}) {
  const [result, setResult] = useState<Result | null>(null), [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController(), body = new FormData();
    body.append('file', imageFile); setResult(null); setError('');
    fetch(`${API}/analysis/brar-preview?image_id=${encodeURIComponent(imageId)}`, {method: 'POST', body, signal: controller.signal})
      .then(async response => { const value = await response.json(); if (!response.ok) throw new Error(value.detail || 'Panoramic prediction failed.'); return value as Result; })
      .then(value => { if (!controller.signal.aborted) setResult(value); })
      .catch(reason => { if (!controller.signal.aborted) setError(String(reason.message || reason)); });
    return () => controller.abort();
  }, [imageId, imageFile]);

  const prediction = result?.prediction;
  const levelProbability = prediction ? prediction.probabilities[`level_${prediction.level}`] ?? 0 : 0;
  const maxProbability = prediction ? Math.max(...Object.values(prediction.probabilities)) : 0;
  const disagreement = !!prediction && levelProbability < maxProbability - 1e-6;
  const sorted = prediction ? Object.values(prediction.probabilities).sort((a, b) => b - a) : [];
  const closeCall = !!prediction && !disagreement && sorted.length > 1 && sorted[0] - sorted[1] < 0.15;
  const weak = !!prediction && levelProbability < 0.5;
  const uncertain = disagreement || closeCall || weak;
  const tone: Tone = !prediction || uncertain ? 'uncertain' : (['low', 'mid', 'high'] as const)[prediction.level - 1];
  const chip = disagreement ? 'Mixed signals' : weak ? 'Low confidence' : closeCall ? 'Close call' : 'Clear lead';

  if (result?.model_status === 'available' && prediction) return <BrarPipelineReport result={result} imageName={imageFile.name} onBack={onBack} clinicalOutputOnly />;
  return <section className="results-page">
    <div className="results-heading"><div><span className="eyebrow">PANORAMIC RADIOGRAPH PROTOTYPE</span><h2>BRAR image-level estimate</h2><p>One estimate for the whole panoramic image.</p></div><div className="pl-actions" style={{margin:0}}><button className="secondary-btn" onClick={onBack}>Back to Image Review</button></div></div>
    <div className="research-disclaimer"><strong>Experimental research output.</strong> Not a per-tooth measurement, diagnosis, stage, grade, or treatment recommendation.</div>
    {!result && !error && <p role="status">Analysing the panoramic radiograph…</p>}
    {error && <p className="save-error" role="alert">{error}</p>}
    {result?.model_status === 'unavailable' && <p className="save-error" role="alert">Model unavailable. {result.model_error}</p>}
    {result?.model_status === 'available' && prediction && <>
      <ResultHero eyebrow="MODEL OUTPUT" title="Predicted BRAR level" tone={tone} value={<>{prediction.level}<span style={{fontSize: 14, opacity: .6}}> / 3</span></>} chip={chip} plain={plainBrar({level:prediction.level,unsure:uncertain}).oneLine} sub={uncertain ? `The model chose Level ${prediction.level}, but the evidence is not decisive. Read the probabilities below rather than the single number.` : `The model places this image at Level ${prediction.level} of 3 on an ordered scale.`} />
      <OrdinalScale label="BRAR levels" steps={STEPS} active={prediction.level - 1} />
      <h4>How the model split its probability</h4>
      <ProbabilityBars items={Object.entries(prediction.probabilities).map(([key, value]) => ({label: key.replace('_', ' '), value}))} />
      <Meter label={`Probability of Level ${prediction.level}`} value={levelProbability} reading={disagreement ? 'Another level has a higher probability than the chosen level. Treat this result as weak.' : weak ? 'Probability is spread across levels, so this is a weak signal.' : closeCall ? 'A neighbouring level is almost as likely.' : 'Clear lead over the other levels.'} />
      <div className="rk-stats"><Stat label="Highest probability" value={`${(maxProbability * 100).toFixed(1)}%`} /><Stat label="Image size" value={result.input ? `${result.input.width}×${result.input.height}` : '—'} /></div>
      <Explain title="How to read this"><p>The model makes two ordered threshold decisions. The predicted level counts how many thresholds it crosses, while the displayed percentages are derived from those decisions.</p><p>When the chosen level is not the largest displayed probability, the result is marked “Mixed signals.” These values are not calibrated chances of being correct.</p></Explain>
      <Explain kind="warn" title="What this does not tell you"><p>It does not locate bone loss, measure any tooth, or diagnose periodontitis. A clinician must interpret the radiograph.</p></Explain>
      <Understanding kind="panoramic" plain={plainBrar({level:prediction.level,unsure:uncertain})}/>
      <Caveats items={result.limitations} meta={result.model_version} />
    </>}
  </section>;
}
