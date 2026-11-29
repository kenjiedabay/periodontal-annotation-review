import type {ReactNode} from 'react';
import './result-kit.css';

export type Tone = 'neutral' | 'low' | 'mid' | 'high' | 'uncertain';

export function ResultHero({eyebrow, title, value, sub, plain, tone = 'neutral', chip}: {
  eyebrow: string; title: string; value: ReactNode; sub?: ReactNode; plain?: ReactNode; tone?: Tone; chip?: string;
}) {
  return <section className={`rk-hero rk-${tone}`} aria-label={title}>
    <div className="rk-hero-text">
      <span className="eyebrow">{eyebrow}</span>
      <h3>{title}</h3>
      {sub && <p>{sub}</p>}
      {plain && <p className="rk-plain"><b>In plain words:</b> {plain}</p>}
    </div>
    <div className="rk-hero-value" aria-live="polite">{value}{chip && <small className="rk-chip">{chip}</small>}</div>
  </section>;
}

export function OrdinalScale({steps, active, label}: {steps: {key: string; name: string; hint?: string}[]; active: number | null; label: string}) {
  return <ol className="rk-scale" aria-label={label}>
    {steps.map((step, index) => <li key={step.key} className={index === active ? 'on' : ''} aria-current={index === active ? 'true' : undefined}>
      <b>{step.name}</b>{step.hint && <span>{step.hint}</span>}
    </li>)}
  </ol>;
}

export function ProbabilityBars({items}: {items: {label: string; value: number}[]}) {
  const top = items.length ? Math.max(...items.map(item => item.value)) : 0;
  return <div className="rk-bars" role="list">
    {items.map(item => <div role="listitem" key={item.label} className={item.value === top ? 'top' : ''}>
      <span>{item.label}</span>
      <div className="rk-track"><div style={{width: `${Math.round(item.value * 100)}%`}} /></div>
      <b>{(item.value * 100).toFixed(1)}%</b>
    </div>)}
  </div>;
}

export function Meter({label, value, reading}: {label: string; value: number; reading: string}) {
  const bounded = Math.max(0, Math.min(1, value));
  return <div className="rk-meter">
    <div className="rk-meter-head"><span>{label}</span><b>{(bounded * 100).toFixed(0)}%</b></div>
    <div className="rk-track" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(bounded * 100)} aria-label={label}><div style={{width: `${bounded * 100}%`}} /></div>
    <small>{reading}</small>
  </div>;
}

export function Explain({title, kind = 'info', children}: {title: string; kind?: 'info' | 'warn'; children: ReactNode}) {
  return <aside className={`rk-explain ${kind}`}><strong>{title}</strong><div>{children}</div></aside>;
}

export function Caveats({items, title = 'Model details and limitations', meta}: {items?: string[]; title?: string; meta?: ReactNode}) {
  return <details className="rk-details"><summary>{title}</summary>{meta && <p className="rk-meta">{meta}</p>}{items?.length ? <ul>{items.map(item => <li key={item}>{item}</li>)}</ul> : null}</details>;
}

export function Stat({label, value}: {label: string; value: ReactNode}) {
  return <div className="rk-stat"><span>{label}</span><strong>{value}</strong></div>;
}
