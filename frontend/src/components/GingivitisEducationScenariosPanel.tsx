import {useEffect, useState} from 'react';
import {getGingivitisEducationScenarios, getGingivitisSyntheticScenario} from '../lib/annotations';
import type {GingivitisEducationScenariosResponse, GingivitisSyntheticScenarioResponse} from '../types';

export function GingivitisSyntheticScenarioImage({imageFile, scenario}: {imageFile?: File; scenario: 'lower_inflammation_reference' | 'worsening_inflammation'}) {
  const [result, setResult] = useState<GingivitisSyntheticScenarioResponse | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    setResult(null); setError('');
    if (!imageFile) return () => { active = false; };
    getGingivitisSyntheticScenario(imageFile, scenario).then(value => { if (active) setResult(value); })
      .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Synthetic illustration unavailable.'); });
    return () => { active = false; };
  }, [imageFile, scenario]);
  const headline = scenario === 'worsening_inflammation' ? 'Illustrative worsening-inflammation appearance' : 'Illustrative lower-inflammation appearance';
  if (!imageFile) return <p>Upload image unavailable for the synthetic illustration.</p>;
  if (error) return <p className="save-error" role="status">Synthetic illustration unavailable: {error}</p>;
  if (!result) return <p role="status">Generating synthetic educational illustration...</p>;
  return <div className="gingivitis-scenario-inline"><img src={result.image_data_url} alt={headline} className="gingivitis-education-image" /><small>{result.disclaimer}</small></div>;
}

export default function GingivitisEducationScenariosPanel({imageFile}: {imageFile?: File}) {
  const [scenarios, setScenarios] = useState<GingivitisEducationScenariosResponse | null>(null);
  const [generated, setGenerated] = useState<GingivitisSyntheticScenarioResponse[] | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    setScenarios(null); setGenerated(null); setError('');
    if (imageFile) {
      Promise.all([
        getGingivitisSyntheticScenario(imageFile, 'lower_inflammation_reference'),
        getGingivitisSyntheticScenario(imageFile, 'worsening_inflammation'),
      ]).then(value => { if (active) setGenerated(value); })
        .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Synthetic illustrations unavailable.'); });
    } else {
      getGingivitisEducationScenarios().then(value => { if (active) setScenarios(value); })
        .catch(reason => { if (active) setError(reason instanceof Error ? reason.message : 'Education examples unavailable.'); });
    }
    return () => { active = false; };
  }, [imageFile]);
  if (generated) {
    const cards = [
      {scenario: generated[0], headline: 'Illustrative lower-inflammation appearance', text: 'An educational lower-inflammation visual reference. It is not a prediction of treatment outcome.'},
      {scenario: generated[1], headline: 'Illustrative worsening-inflammation appearance', text: 'An educational worsening visual reference. It is not a prediction of future disease course.'},
    ];
    return <div className="pl-grid gingivitis-education-scenarios">
      {cards.map(({scenario, headline, text}) => <article className="pl-card" key={scenario.scenario}>
        <h4>{headline}</h4><img src={scenario.image_data_url} alt={headline} className="gingivitis-education-image" />
        <p>{text}</p><small>Generated from this upload using a synthetic education-only model.</small>
      </article>)}
      <p className="rk-meta gingivitis-education-disclaimer">{generated[0].disclaimer}</p>
    </div>;
  }
  if (error) return <p className="save-error" role="status"><strong>Educational scenario images unavailable.</strong> {error}</p>;
  if (!scenarios) return <p role="status">Loading educational scenario illustrations…</p>;
  const cards = [scenarios.lower_inflammation_reference, scenarios.worsening_illustration];
  return <div className="pl-grid gingivitis-education-scenarios">
    {cards.map((scenario, index) => <article className="pl-card" key={`${scenario.pair_id}-${index}`}>
      <h4>{scenario.headline}</h4>
      <img src={scenario.image_data_url} alt={scenario.headline} className="gingivitis-education-image" />
      <p>{scenario.text}</p>
      <small>Source: {scenario.source}. Dataset example {scenario.pair_id}; not the uploaded patient image.</small>
    </article>)}
    <p className="rk-meta gingivitis-education-disclaimer">{scenarios.disclaimer}</p>
  </div>;
}
