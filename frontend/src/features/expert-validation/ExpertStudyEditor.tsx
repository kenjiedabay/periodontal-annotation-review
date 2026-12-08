import { useState } from 'react';
import { blankMark, blankTooth, type Assessment, type Landmark, type ModelInstance, type Point } from './expertValidation';

/**
 * Expert Study Editor
 */

type Target = { tooth: number; side?: number; root?: number; kind: 'cej' | 'crest' | 'apex' | 'polygon' };
type Props = { dataset?: string; image: string; width: number; height: number; value: Assessment; onChange?: (value: Assessment) => void; severity: string[]; model?: ModelInstance[]; label?: string; hasPriorReview?: boolean; selectionPoint?: Point | null };

export function Radiograph({ image, width, height, value, model, onPoint, zoom = 1, label = 'Expert annotations', selectionPoint }: Props & { onPoint?: (p: Point) => void; zoom?: number; selectionPoint?: Point | null }) {
  return <div className="ev-radiograph"><svg aria-label={label} viewBox={`0 0 ${width} ${height}`} style={{ width: `${zoom * 100}%`, minWidth: '100%' }} onClick={event => {
    if (!onPoint) return;
    const transform = event.currentTarget.getScreenCTM();
    if (!transform) return;
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
    onPoint([Math.max(0, Math.min(width - 1, p.x)), Math.max(0, Math.min(height - 1, p.y))]);
  }}>
    <image href={image} width={width} height={height} />
    {selectionPoint && <><circle cx={selectionPoint[0]} cy={selectionPoint[1]} r={width / 90} fill="#36dcc5" stroke="#111" strokeWidth={width / 500} /><text x={selectionPoint[0] + width / 80} y={selectionPoint[1]} fontSize={width / 55} fill="#36dcc5" stroke="#111" strokeWidth={width / 1000} paintOrder="stroke">Selected tooth</text></>}
    {value.teeth.map(tooth => <g key={tooth.tooth_key}>
      {tooth.mask_polygon.length > 0 && <polygon points={tooth.mask_polygon.map(p => p.join(',')).join(' ')} fill="#36dcc522" stroke="#36dcc5" strokeWidth={width / 500} />}
      {[...tooth.roots.map(r => ({ mark: r.apex, label: `${tooth.fdi || '?'} ${r.root_id}` })), ...tooth.surfaces.flatMap(s => [{ mark: s.cej, label: `${tooth.fdi || '?'} ${s.surface} CEJ` }, { mark: s.crest, label: `${tooth.fdi || '?'} ${s.surface} crest` }])].map(({ mark, label: text }, i) => mark.point && mark.state === 'visible' && <g key={i}>
        <circle cx={mark.point[0]} cy={mark.point[1]} r={width / 105} fill="#ff1744" stroke="#ffffff" strokeWidth={width / 300} />
        <text x={mark.point[0] + width / 100} y={mark.point[1]} fontSize={width / 65} fill="#fff" stroke="#111" strokeWidth={width / 1000} paintOrder="stroke">{text}</text>
      </g>)}
    </g>)}
    {model?.map(instance => <g key={instance.instance_id}>
      {instance.mask_url && <image href={instance.mask_url} width={width} height={height} opacity={.28} />}
      <rect x={instance.bbox[0]} y={instance.bbox[1]} width={instance.bbox[2] - instance.bbox[0]} height={instance.bbox[3] - instance.bbox[1]} fill="none" stroke="#6ff0d9" strokeWidth={width / 400} />
      <text x={instance.bbox[0]} y={Math.max(width / 40, instance.bbox[1])} fill="#6ff0d9" fontSize={width / 40}>Instance {instance.instance_id}</text>
      {instance.landmarks?.map(p => <circle key={p.type} cx={p.x} cy={p.y} r={width / 150} fill={p.confidence >= .45 ? '#ffdd69' : '#ff84b7'}><title>{p.type}: confidence {p.confidence.toFixed(3)}</title></circle>)}
    </g>)}
  </svg></div>;
}

export default function ExpertStudyEditor(props: Props) {
  const { value, onChange, severity } = props;
  const [selected, setSelected] = useState(0); const [target, setTarget] = useState<Target | null>(null);
  const tooth = value.teeth[selected];
  function edit(fn: (draft: Assessment) => void) { const copy = structuredClone(value); fn(copy); onChange?.(copy); }
  function markControl(mark: Landmark, label: string, location: Target) {
    const update = (fn: (mark: Landmark) => void) => edit(d => {
      const t = d.teeth[location.tooth];
      fn(location.kind === 'apex' ? t.roots[location.root!].apex : t.surfaces[location.side!][location.kind as 'cej' | 'crest']);
    });
    return <fieldset className="ev-mark" key={label}><legend>{label}</legend>
      <label>Visibility<select aria-label={`${label} visibility`} value={mark.state} onChange={e => {
        setTarget(null); const state = e.target.value as Landmark['state'];
        // Visible coordinates are created by explicit image placement only.
        if (state === 'visible') { setTarget(location); return; }
        update(m => { m.state = state; m.point = null; });
      }}><option value="visible">Visible (place on image)</option><option value="not_visible">Not visible</option><option value="uncertain">Uncertain</option><option value="not_applicable">Not applicable</option></select></label>
      <button type="button" onClick={() => setTarget(location)}>Place {label}</button>
      <span>{mark.point ? `${mark.point[0].toFixed(1)}, ${mark.point[1].toFixed(1)} px` : 'No coordinate'}</span>
      <label>Visibility reason<input aria-label={`${label} reason`} value={mark.reason} onChange={e => update(m => { m.reason = e.target.value; })} /></label>
    </fieldset>;
  }
  return <div className="ev-editor">
    <div className="ev-image-column"><div className="ev-toolbar"><span>Image fitted to the available width</span><button onClick={() => setTarget(null)}>Stop placing</button></div>
      <p role="status">{target ? target.kind === 'polygon' ? 'Click around the tooth outline. Stop placing when finished.' : `Click the visible ${target.kind} in the original radiograph.` : 'Select a landmark to place it. Coordinates remain in original-image pixels.'}</p>
      <Radiograph {...props} zoom={1} onPoint={target ? p => {
        edit(d => { const t = d.teeth[target.tooth]; if (target.kind === 'polygon') { t.mask_polygon.push(p); return; }
          const mark = target.kind === 'apex' ? t.roots[target.root!].apex : t.surfaces[target.side!][target.kind];
          mark.state = 'visible'; mark.point = p; mark.reason = '';
        });
        if (target.kind !== 'polygon') setTarget(null);
      } : undefined} />
      <p>Use the anatomical CEJ only. Crown edges, restorations and restoration margins must not substitute for CEJ. Leave invisible or ambiguous landmarks without coordinates.</p>
    </div>
    <div className="ev-fields">
      <label>Image quality<select aria-label="Image quality" value={value.quality} onChange={e => edit(d => { d.quality = e.target.value; })}><option value="suitable">Suitable</option><option value="limited">Limited</option><option value="unusable">Unusable</option></select></label>
      <label>Assessability<select aria-label="Assessability" value={value.assessability} onChange={e => edit(d => { d.assessability = e.target.value; })}><option value="assessable">Assessable</option><option value="partially_assessable">Partially assessable</option><option value="not_assessable">Not assessable</option></select></label>
      <label>Image uncertainty reasons (one per line)<textarea aria-label="Image uncertainty reasons (one per line)" value={value.uncertainty_reasons.join('\n')} onChange={e => edit(d => { d.uncertainty_reasons = e.target.value.split('\n'); })} /></label>
      <label>Reviewer comments<textarea aria-label="Reviewer comments" value={value.comments} onChange={e => edit(d => { d.comments = e.target.value; })} /></label>
      <label className="ev-check"><input type="checkbox" checked={value.cej_rule_confirmed} onChange={e => edit(d => { d.cej_rule_confirmed = e.target.checked; })} />I used anatomical CEJ; I did not substitute restoration or crown margins.</label>
      <div className="ev-toolbar"><label>Tooth<select value={selected} onChange={e => { setSelected(Number(e.target.value)); setTarget(null); }}>{value.teeth.map((t, i) => <option key={t.tooth_key} value={i}>{t.fdi || 'Unknown FDI'} · {t.tooth_key}</option>)}</select></label><button onClick={() => { edit(d => { d.teeth.push(blankTooth()); }); setSelected(value.teeth.length); setTarget(null); }}>+ Create missing tooth annotation</button></div>
      {tooth && <fieldset><legend>Tooth assessment</legend>
        <label>Annotation provenance<select value={tooth.annotation_provenance} onChange={e => edit(d => { d.teeth[selected].annotation_provenance = e.target.value as typeof tooth.annotation_provenance; })}><option value="expert_created">Expert-created / missing annotation added</option>{props.hasPriorReview && <><option value="expert_corrected">Expert-corrected saved annotation</option><option value="existing_annotation_accepted">Existing saved expert annotation accepted</option></>}</select></label>
        <label>FDI tooth number (blank if unknown)<input value={tooth.fdi || ''} pattern="[1-4][1-8]" maxLength={2} onChange={e => edit(d => { d.teeth[selected].fdi = e.target.value || null; })} /></label>
        <label>Tooth type<select value={tooth.tooth_type} onChange={e => edit(d => { d.teeth[selected].tooth_type = e.target.value; })}>{['unknown', 'incisor', 'canine', 'premolar', 'molar'].map(x => <option key={x}>{x}</option>)}</select></label>
        <label>Root information<input value={tooth.root_information} onChange={e => edit(d => { d.teeth[selected].root_information = e.target.value; })} /></label>
        <button onClick={() => edit(d => { d.teeth[selected].roots.push({ root_id: 'root-' + (tooth.roots.length + 1), apex: blankMark() }); })}>Add anatomical root</button>
        {tooth.roots.map((root, i) => <div key={root.root_id}><strong>{root.root_id}</strong>{markControl(root.apex, `${root.root_id} apex`, { tooth: selected, root: i, kind: 'apex' })}</div>)}
        {tooth.surfaces.map((surface, i) => <fieldset key={surface.surface}><legend>{surface.surface}</legend>
          <label>{surface.surface} annotation provenance<select value={surface.annotation_provenance} onChange={e => edit(d => { d.teeth[selected].surfaces[i].annotation_provenance = e.target.value as typeof surface.annotation_provenance; })}><option value="expert_created">Expert-created / missing label added</option>{props.hasPriorReview && <><option value="expert_corrected">Expert-corrected saved label</option><option value="existing_annotation_accepted">Existing saved expert label accepted</option></>}</select></label>
          <label>{surface.surface} localized radiographic bone-loss finding<select value={surface.finding} onChange={e => edit(d => { const selectedSurface = d.teeth[selected].surfaces[i]; selectedSurface.finding = e.target.value; if (selectedSurface.finding === 'absent') { selectedSurface.pattern = 'indeterminate'; selectedSurface.severity = 'indeterminate'; selectedSurface.uncertainty_reasons = []; } })}><option value="present">Evident</option><option value="absent">Not evident</option><option value="indeterminate">Indeterminate</option><option value="not_assessable">Not assessable</option></select></label>
          {surface.finding === 'absent' && <small>No CEJ, crest, apex, or RBL measurement is required for a not-evident finding. The bone-loss pattern is not applicable.</small>}
          <label>{surface.surface} bone-loss pattern<select value={surface.pattern} onChange={e => edit(d => { d.teeth[selected].surfaces[i].pattern = e.target.value; })}><option value="horizontal">Horizontal</option><option value="angular">Angular / vertical</option><option value="indeterminate">Indeterminate</option><option value="not_assessable">Not assessable</option></select></label>
          {severity.length > 0 && <label>{surface.surface} protocol-defined severity<select value={surface.severity} onChange={e => edit(d => { d.teeth[selected].surfaces[i].severity = e.target.value; })}>{[...severity, 'indeterminate', 'not_assessable'].map(x => <option key={x}>{x}</option>)}</select></label>}
          {markControl(surface.cej, `${surface.surface} CEJ`, { tooth: selected, side: i, kind: 'cej' })}
          {markControl(surface.crest, `${surface.surface} crest`, { tooth: selected, side: i, kind: 'crest' })}
          <label>{surface.surface} root apex<select value={surface.root_id || ''} onChange={e => edit(d => { d.teeth[selected].surfaces[i].root_id = e.target.value || null; })}><option value="">Unresolved / not assessable</option>{tooth.roots.map(r => <option key={r.root_id}>{r.root_id}</option>)}</select></label>
          <label>Derived {surface.surface} RBL (%)<output>{surface.rbl_percent == null ? 'Not available until valid CEJ, crest, and linked apex are saved' : surface.rbl_percent.toFixed(2)}</output></label>
          <label>{surface.surface} uncertainty reasons<textarea value={surface.uncertainty_reasons.join('\n')} onChange={e => edit(d => { d.teeth[selected].surfaces[i].uncertainty_reasons = e.target.value.split('\n'); })} /></label>
          <label>{surface.surface} notes<textarea value={surface.notes} onChange={e => edit(d => { d.teeth[selected].surfaces[i].notes = e.target.value; })} /></label>
        </fieldset>)}
        {props.dataset === 'denpar' && <><div className="ev-toolbar"><button onClick={() => setTarget({ tooth: selected, kind: 'polygon' })}>Draw reference tooth mask</button><button onClick={() => edit(d => { d.teeth[selected].mask_polygon.pop(); })}>Undo last mask vertex</button><button onClick={() => { edit(d => { d.teeth[selected].mask_polygon = []; }); setTarget(null); }}>Clear draft mask</button></div>
        <small>{tooth.mask_polygon.length} outline vertices. Reference masks are optional; outline the whole tooth only when assessable.</small></>}
        <button onClick={() => { edit(d => { d.teeth.splice(selected, 1); }); setSelected(0); setTarget(null); }}>Remove tooth from this draft</button>
      </fieldset>}
    </div>
  </div>;
}
