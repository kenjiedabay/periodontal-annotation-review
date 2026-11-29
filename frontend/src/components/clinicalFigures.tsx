import {useEffect,useRef,useState, type ReactNode} from 'react';

export type Box = [number, number, number, number];

export const padBox = (b: Box, w: number, h: number, margin = 0.7): Box => {
  const bw = b[2] - b[0], bh = b[3] - b[1];
  return [Math.max(0, b[0] - bw * margin), Math.max(0, b[1] - bh * margin), Math.min(w, b[2] + bw * margin), Math.min(h, b[3] + bh * margin)];
};

function FullImageDialog({label,onClose,children}:{label:string;onClose:()=>void;children:ReactNode}) {
  const closeRef=useRef<HTMLButtonElement>(null);
  useEffect(()=>{
    const previous=document.body.style.overflow;
    const key=(event:KeyboardEvent)=>{if(event.key==='Escape')onClose()};
    document.body.style.overflow='hidden';
    document.addEventListener('keydown',key);
    closeRef.current?.focus();
    return()=>{document.body.style.overflow=previous;document.removeEventListener('keydown',key)};
  },[onClose]);
  return <div className="co-lightbox-backdrop" onMouseDown={event=>{if(event.target===event.currentTarget)onClose()}}>
    <section className="co-lightbox" role="dialog" aria-modal="true" aria-label={`Full image: ${label}`}>
      <header><strong>{label}</strong><button ref={closeRef} type="button" onClick={onClose} aria-label="Close full image">Close</button></header>
      <div className="co-lightbox-image">{children}</div>
    </section>
  </div>;
}

/** Severity ramp: teal (low) â†’ red (high). */
const RAMP = ['#4fae8f', '#9bc46a', '#e3b341', '#e8883a', '#d9534f'];
export const rampColor = (i: number, n: number) => RAMP[Math.round(i * (RAMP.length - 1) / Math.max(1, n - 1))];
const pctColor = (pct: number) => RAMP[Math.min(RAMP.length - 1, Math.floor(pct / 15))];

/* â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Source image with overlays â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

/** `children` receives u = visible width / 220 so markers keep a constant on-screen size. */
export function Radiograph({src, width, height, label, tag, badge, focus, children}: {
  src: string; width: number; height: number; label: string; tag?: string;
  badge?: {text: string; tone?: 'warn' | 'info'};
  focus?: Box; children?: (u: number) => ReactNode;
}) {
  const [full,setFull]=useState(false);
  const [x1, y1, x2, y2] = focus ?? [0, 0, width, height];
  return <><figure className="co-fig">
    <div className="co-frame">
      <svg viewBox={`${x1} ${y1} ${x2 - x1} ${y2 - y1}`} role="img" aria-label={label} preserveAspectRatio="xMidYMid meet">
        <image href={src} width={width} height={height} />
        {children?.((x2 - x1) / 220)}
      </svg>
      {badge && <span className={`co-badge co-badge-${badge.tone ?? 'info'}`}>{badge.text}</span>}
      <button className="co-full-image-button" type="button" onClick={()=>setFull(true)}>View full image</button>
    </div>
    {tag && <figcaption>{tag}</figcaption>}
  </figure>{full&&<FullImageDialog label={label} onClose={()=>setFull(false)}><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${label}, full image`} preserveAspectRatio="xMidYMid meet"><image href={src} width={width} height={height}/>{children?.(width/220)}</svg></FullImageDialog>}</>;
}

/** A ready-made image, e.g. a Grad-CAM overlay URL from the API. */
export function ImageFigure({src, alt, tag}: {src: string; alt: string; tag?: string}) {
  const[full,setFull]=useState(false);
  return <><figure className="co-fig"><div className="co-frame"><img src={src} alt={alt}/><button className="co-full-image-button" type="button" onClick={()=>setFull(true)}>View full image</button></div>{tag&&<figcaption>{tag}</figcaption>}</figure>{full&&<FullImageDialog label={alt} onClose={()=>setFull(false)}><img src={src} alt={`${alt}, full image`}/></FullImageDialog>}</>;
}

export function Figures({children, legend}: {children: ReactNode; legend?: ReactNode}) {
  return <div className="co-figs-wrap"><div className="co-figs">{children}</div>{legend && <div className="co-legend">{legend}</div>}</div>;
}

export function Key({color, hollow, children}: {color: string; hollow?: boolean; children: ReactNode}) {
  return <span><i style={hollow ? {border: `2px solid ${color}`} : {background: color}} />{children}</span>;
}

/* â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Before / after slider â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

export function CompareSlider({src, width, height, label, overlay}: {
  src: string; width: number; height: number; label: string; overlay: (u: number) => ReactNode;
}) {
  const [v, setV] = useState(50);
  const [full,setFull]=useState(false);
  const vb = `0 0 ${width} ${height}`;
  return <><figure className="co-fig">
    <div className="co-frame co-cmp">
      <svg viewBox={vb} role="img" aria-label={`${label}: original`}><image href={src} width={width} height={height} /></svg>
      <svg className="co-cmp-top" viewBox={vb} role="img" aria-label={`${label}: with model layers`} style={{clipPath: `inset(0 0 0 ${v}%)`}}>
        <image href={src} width={width} height={height} />{overlay(width / 220)}
      </svg>
      <span className="co-cmp-line" style={{left: `${v}%`}} />
      <span className="co-cmp-tag co-cmp-l">Original</span><span className="co-cmp-tag co-cmp-r">Model layers</span>
      <button className="co-full-image-button" type="button" onClick={()=>setFull(true)}>View full image</button>
    </div>
    <input type="range" min={0} max={100} value={v} onChange={e => setV(Number(e.target.value))} aria-label="Drag to compare original and model layers" />
  </figure>{full&&<FullImageDialog label={`${label}: model layers`} onClose={()=>setFull(false)}><svg viewBox={vb} role="img" aria-label={`${label}: full image with model layers`} preserveAspectRatio="xMidYMid meet"><image href={src} width={width} height={height}/>{overlay(width/220)}</svg></FullImageDialog>}</>;
}

/* â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Gauge (ordered severity) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

const pt = (cx: number, cy: number, r: number, deg: number) => [cx + r * Math.cos(deg * Math.PI / 180), cy - r * Math.sin(deg * Math.PI / 180)];

export function Gauge({steps, active, value, sub}: {steps: string[]; active: number | null; value: string; sub?: string}) {
  const n = steps.length, cx = 100, cy = 100, R = 84, r = 58;
  const seg = (i: number) => {
    const a0 = 180 - i * 180 / n - 1.5, a1 = 180 - (i + 1) * 180 / n + 1.5;
    const [x0, y0] = pt(cx, cy, R, a0), [x1, y1] = pt(cx, cy, R, a1), [x2, y2] = pt(cx, cy, r, a1), [x3, y3] = pt(cx, cy, r, a0);
    return `M${x0} ${y0}A${R} ${R} 0 0 1 ${x1} ${y1}L${x2} ${y2}A${r} ${r} 0 0 0 ${x3} ${y3}Z`;
  };
  const needle = active === null ? null : pt(cx, cy, R - 8, 180 - (active + 0.5) * 180 / n);
  return <figure className="co-fig co-gauge">
    <svg viewBox="0 0 200 128" role="img" aria-label={`Severity gauge: ${value}`}>
      {steps.map((s, i) => <path key={s} d={seg(i)} fill={rampColor(i, n)} opacity={active === null || i === active ? 1 : .28} />)}
      {needle && <><line x1={cx} y1={cy} x2={needle[0]} y2={needle[1]} stroke="#1f3a35" strokeWidth="3.5" strokeLinecap="round" /><circle cx={cx} cy={cy} r="6" fill="#1f3a35" /></>}
      <text x={cx} y="124" textAnchor="middle" className="co-gauge-value">{value}</text>
    </svg>
    <ol>{steps.map((s, i) => <li key={s} className={i === active ? 'on' : ''}>{s}</li>)}</ol>
    {sub && <figcaption>{sub}</figcaption>}
  </figure>;
}

/* â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Tooth strip (arch map) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

export function ToothStrip({teeth, highlight}: {teeth: {id: number; x: number; pct: number | null}[]; highlight?: number}) {
  const row = [...teeth].sort((a, b) => a.x - b.x);
  const w = 44;
  return <figure className="co-fig co-teeth">
    <div className="co-teeth-scroll">
      <svg viewBox={`0 0 ${Math.max(row.length, 1) * w} 96`} style={{minWidth: Math.max(row.length, 1) * 40}} role="img" aria-label="Detected teeth coloured by highest bone-loss estimate">
        {row.map((t, i) => <g key={t.id} transform={`translate(${i * w + 4} 6)`}>
          <path d="M3 10Q18 -2 33 10L31 34Q29 66 18 66Q7 66 5 34Z" fill={t.pct === null ? '#dfe6e3' : pctColor(t.pct)} stroke={t.id === highlight ? '#1f3a35' : '#fff'} strokeWidth={t.id === highlight ? 3 : 1.5} />
          <text x="18" y="80" textAnchor="middle" className="co-tooth-pct">{t.pct === null ? 'â€”' : `${t.pct.toFixed(0)}%`}</text>
          <text x="18" y="91" textAnchor="middle" className="co-tooth-id">#{t.id}</text>
        </g>)}
      </svg>
    </div>
    <figcaption>Left to right as seen in the image. Colour = highest surface bone-loss estimate. Detected index, not FDI number.</figcaption>
  </figure>;
}

/* â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Schematic bone-loss diagram â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

export function BoneLossDiagram({percent}: {percent: number}) {
  const cej = 52, apex = 168, crest = cej + Math.min(100, Math.max(0, percent)) / 100 * (apex - cej);
  return <figure className="co-fig co-schema">
    <svg viewBox="0 0 200 190" role="img" aria-label={`Schematic: bone level ${percent.toFixed(0)} percent of the way from CEJ to root apex`}>
      <path d={`M0 ${crest}L68 ${crest + 4}L70 190L0 190Z M200 ${crest}L132 ${crest + 4}L130 190L200 190Z`} fill="#e8d9bf" />
      <path d={`M72 ${cej}Q70 8 100 8Q130 8 128 ${cej}L122 ${apex - 20}Q116 ${apex} 100 ${apex}Q84 ${apex} 78 ${apex - 20}Z`} fill="#fbfaf6" stroke="#7d8b86" strokeWidth="2" />
      <line x1="10" y1={cej} x2="190" y2={cej} stroke="#2ee6a6" strokeWidth="2" strokeDasharray="5 4" />
      <line x1="10" y1={crest} x2="190" y2={crest} stroke="#e08a00" strokeWidth="2.5" />
      <line x1="10" y1={apex} x2="190" y2={apex} stroke="#c44dd6" strokeWidth="1.5" strokeDasharray="2 4" />
      <path d={`M176 ${cej}V${crest}`} stroke="#1f3a35" strokeWidth="2" markerEnd="url(#co-ar)" />
      <defs><marker id="co-ar" markerWidth="6" markerHeight="6" refX="3" refY="5" orient="auto"><path d="M0 0L3 6L6 0Z" fill="#1f3a35" /></marker></defs>
      <text x="8" y={cej - 5} className="co-svg-note" fill="#1a9e75">CEJ</text>
      <text x="8" y={crest - 5} className="co-svg-note" fill="#b36d00">Bone crest</text>
      <text x="8" y={apex - 5} className="co-svg-note" fill="#a43bb5">Root apex</text>
      <text x="172" y={(cej + crest) / 2 + 4} textAnchor="end" className="co-svg-note" fill="#1f3a35">{percent.toFixed(0)}%</text>
    </svg>
    <figcaption>Schematic only. Shows how the estimate is defined: distance from CEJ to bone crest as a share of CEJ to apex. It is not traced from this image.</figcaption>
  </figure>;
}

/* â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Bars â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

export function Bars({items, caption}: {items: {label: string; value: number; text: string; color?: string}[]; caption?: string}) {
  return <figure className="co-fig co-bars">
    {items.length ? items.map(item => <div key={item.label} className="co-bar">
      <span>{item.label}</span>
      <div><i style={{width: `${Math.max(0, Math.min(1, item.value)) * 100}%`, background: item.color}} /></div>
      <b>{item.text}</b>
    </div>) : <p>No values to chart.</p>}
    {caption && <figcaption>{caption}</figcaption>}
  </figure>;
}

/* â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Locked / not-produced visuals â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

const Lock = () => <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><rect x="5" y="11" width="14" height="10" rx="2" fill="none" stroke="currentColor" strokeWidth="2" /><path d="M8 11V8a4 4 0 0 1 8 0v3" fill="none" stroke="currentColor" strokeWidth="2" /></svg>;

/** Shows exactly which evidence is missing. Draws no predicted image. */
export function DataNeeds({title, items}: {title: string; items: {label: string; have: boolean}[]}) {
  return <figure className="co-fig co-needs">
    <div className="co-frame co-locked">
      <div><Lock /><b>{title}</b></div>
      <ul>{items.map(i => <li key={i.label} className={i.have ? 'yes' : 'no'}><span aria-hidden="true">{i.have ? 'âœ“' : 'âœ•'}</span>{i.label}</li>)}</ul>
    </div>
  </figure>;
}

export function NoFigure({title, reason}: {title: string; reason: string}) {
  return <figure className="co-fig co-needs"><div className="co-frame co-locked"><div><Lock /><b>{title}</b></div><p>{reason}</p></div></figure>;
}

