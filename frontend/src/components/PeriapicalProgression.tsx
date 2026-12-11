import {useEffect, useMemo, useRef, useState, type PointerEvent} from 'react';
import type {UnifiedModelReviewResponse} from '../types';
import {computeOverlayScenarios, getScenarioConfig, measureLocalizedRbl, contourInputs, getContourProposals, contourReason, type ContourReview, type AutomaticOverlaySurface, type LocalizedTooth, type OverlayResponse, type ProjectedSurface} from '../lib/rblScenarios';
import {ASSUMED_ROOT_LENGTH_MM, positiveLength, projectedRbl, type ScenarioCandidate} from '../lib/rblScenarioModel';
import {downloadBlob} from '../lib/download';
import {ProgressionRadiograph, ProgressionGraph} from './RblProjectionFigure';
import {Key} from './clinicalFigures';
import {useToothExclusion} from '../lib/useToothExclusion';
import {POLYGON_STYLE, scenarioAtMonth, UNTREATED_TIMELINE_MONTHS, ADVANCED_RBL_TARGETS, RECOVERY_LEVELS, HEALTHY_BONE_TARGET} from '../lib/rblPolygons';
import {contourRegion, assessContourRegion, assessRecoveryRegion} from '../lib/rblInterproximal';
import './periapicalProgression.css';

type Marks = NonNullable<ScenarioCandidate['landmarks']>;
type Edit = {landmarks: Marks; confirmed: boolean; reviewer_id: string};
const keyOf = (tooth: string, surface: string) => JSON.stringify([tooth, surface]);

export function usePeriapicalProgression(review: UnifiedModelReviewResponse, imageSrc: string) {
  const batch = review.localized_rbl;
  const image = useMemo(() => ({imageId: review.image_id, src: imageSrc, width: review.connected_perio_kpt.width, height: review.connected_perio_kpt.height}), [review.image_id, imageSrc, review.connected_perio_kpt.width, review.connected_perio_kpt.height]);
  const [months, setMonths] = useState(60);
  const [showLandmarks, setShowLandmarks] = useState(false);
  const [root, setRoot] = useState(String(ASSUMED_ROOT_LENGTH_MM.default));
  const [selectedTooth, setSelectedTooth] = useState('');
  const [selectedSurface, setSelectedSurface] = useState('');
  const [manualTeeth, setManualTeeth] = useState<LocalizedTooth[]>([]);
  const [edits, setEdits] = useState<Record<string, Edit>>({});
  const [contourDecisions, setContourDecisions] = useState<Record<string, {signature: string; decision: 'reviewer_confirmed' | 'rejected'; reviewer_id: string}>>({});
  const [response, setResponse] = useState<{key: string; data: OverlayResponse} | null>(null);
  const [error, setError] = useState('');
  const [contourResponse, setContourResponse] = useState<{key: string; data: ContourReview} | null>(null);
  const [contourError, setContourError] = useState('');
  const [contourLoading, setContourLoading] = useState(false);
  const [contourRetry, setContourRetry] = useState(0);
  const teeth = useMemo(() => [...(batch?.teeth ?? []), ...manualTeeth], [batch, manualTeeth]);
  const rootMm = positiveLength(root);
  useEffect(() => {
    const controller = new AbortController();
    getScenarioConfig(controller.signal).then(c => setRoot(String(c.assumed_root_length_mm)))
      .catch(e => {if (!controller.signal.aborted) setError(String(e.message || e));});
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const tooth = teeth.find(t => t.tooth_id === selectedTooth) ?? teeth.find(t => t.surfaces.length) ?? teeth[0];
    if (tooth && tooth.tooth_id !== selectedTooth) setSelectedTooth(tooth.tooth_id);
  }, [teeth, selectedTooth]);
  const tooth = teeth.find(t => t.tooth_id === selectedTooth);
  const liveSurfaces = useMemo<AutomaticOverlaySurface[]>(() => teeth.flatMap(t => {
    const originals: AutomaticOverlaySurface[] = t.surfaces.map(s => ({tooth_id: t.tooth_id, surface_id: s.surface_id,
      landmarks: s.landmarks, rbl_percent: s.rbl_percent,
      review_status: (s.review_status === 'unreviewed' ? 'unreviewed' : 'automatic_gates_passed') as AutomaticOverlaySurface['review_status'],
      landmark_reliability: s.landmark_reliability ?? 'acceptable' as const}));
    for (const [key, edit] of Object.entries(edits)) {
      const [toothId, surfaceId] = JSON.parse(key) as [string, string];
      if (toothId !== t.tooth_id) continue;
      const replacement: AutomaticOverlaySurface = {tooth_id: toothId, surface_id: surfaceId,
        landmarks: edit.landmarks, rbl_percent: projectedRbl(edit.landmarks),
        review_status: edit.confirmed ? 'reviewer_confirmed' : 'unreviewed',
        reviewer_id: edit.confirmed ? edit.reviewer_id : null, landmark_reliability: 'acceptable'};
      const index = originals.findIndex(s => s.surface_id === surfaceId);
      if (index >= 0) originals[index] = replacement;
      else originals.push(replacement);
    }
    return originals;
  }), [teeth, edits]);
  const toothSurfaces = liveSurfaces.filter(s => s.tooth_id === selectedTooth);
  const selected = toothSurfaces.find(s => s.surface_id === selectedSurface) ?? toothSurfaces[0];
  const requestKey = JSON.stringify([image.imageId, image.width, image.height, liveSurfaces, rootMm]);
  const validated = response?.key === requestKey ? response.data : null;
  const result = useMemo(() => validated ? scenarioAtMonth(validated, liveSurfaces, months) : null, [validated, liveSurfaces, months]);
  const timeline = useMemo(() => UNTREATED_TIMELINE_MONTHS.map(months => {
    const result = validated ? scenarioAtMonth(validated, liveSurfaces, months) : null;
    const surfaces = result?.surfaces.filter((s): s is ProjectedSurface => s.status === 'projected') ?? [];
    return {months, result, surfaces};
  }), [validated, liveSurfaces]);
  useEffect(() => {
    const controller = new AbortController(); setResponse(null);
    if (!liveSurfaces.length || rootMm === null) return () => controller.abort();
    setError('');
    computeOverlayScenarios(image, liveSurfaces, rootMm, 60, controller.signal).then(data => {
      if (!controller.signal.aborted) setResponse({key: requestKey, data});
    }).catch(e => {if (!controller.signal.aborted) setError(String(e.message || e));});
    return () => controller.abort();
  }, [requestKey]);
  const projected = result?.surfaces.filter((s): s is ProjectedSurface => s.status === 'projected') ?? [];
  const current = projected.find(s => s.tooth_id === selectedTooth && (!selected || s.surface_id === selected.surface_id));
  const exclusion = useToothExclusion(image, batch?.tooth_protection_mask_urls ?? [], batch?.detected_tooth_count ?? 0);
  const contourPayload = useMemo(() => contourInputs(batch?.teeth ?? [], liveSurfaces, batch?.tooth_protection_mask_urls ?? []), [batch, liveSurfaces]);
  const contourKey = JSON.stringify([image.imageId, image.src, contourPayload]);
  const initialContourKey = JSON.stringify([image.imageId, image.src, contourInputs(batch?.teeth ?? [],
    (batch?.teeth ?? []).flatMap(t => t.surfaces.map(s => ({tooth_id: t.tooth_id, surface_id: s.surface_id, landmarks: s.landmarks}))),
    batch?.tooth_protection_mask_urls ?? [])]);
  const canTraceContour = contourPayload.teeth.filter(t => t.surfaces.length).length >= 2 && contourPayload.tooth_protection_mask_urls.length > 0;
  useEffect(() => {
    const controller = new AbortController(); setContourError(''); setContourResponse(null); setContourLoading(false);
    if (!canTraceContour || (!contourRetry && contourKey === initialContourKey && batch?.contour_review)) return () => controller.abort();
    setContourLoading(true);
    getContourProposals(image, contourPayload, controller.signal).then(data => {
      if (!controller.signal.aborted) setContourResponse({key: contourKey, data});
    }).catch(e => {if (!controller.signal.aborted) setContourError(String(e.message || e));})
      .finally(() => {if (!controller.signal.aborted) setContourLoading(false);});
    return () => controller.abort();
  }, [contourKey, contourRetry, initialContourKey, batch?.contour_review]);
  const contourReview = contourResponse?.key === contourKey ? contourResponse.data
    : contourKey === initialContourKey ? batch?.contour_review : undefined;
  const proposals = contourReview?.proposals ?? [];
  const contourExplanation = contourError || (!canTraceContour ? 'Complete CEJ, crest and apex landmarks on two neighboring teeth and their tooth masks are required. Missing anatomy cannot be invented.' : contourReason(contourReview));
  const signature = (proposal: typeof proposals[number]) => JSON.stringify([contourKey, proposal.points,
    proposal.surface_refs.map(ref => liveSurfaces.find(s => s.tooth_id === ref.tooth_id && s.surface_id === ref.surface_id))]);
  const contourProposals = proposals.map(proposal => {
    const decision = contourDecisions[proposal.contour_id];
    const usable = proposal.surface_refs.every((ref, i) => liveSurfaces.some(s => {
      if (s.tooth_id !== ref.tooth_id || s.surface_id !== ref.surface_id || s.review_status === 'unreviewed' || !s.landmarks) return false;
      const root = Math.hypot(s.landmarks.apex[0] - s.landmarks.cej[0], s.landmarks.apex[1] - s.landmarks.cej[1]);
      const point = proposal.points[i ? proposal.points.length - 1 : 0];
      return !!point && Math.hypot(point[0] - s.landmarks.crest[0], point[1] - s.landmarks.crest[1]) <= Math.max(4, root * .12);
    }));
    return {...proposal, review_status: decision?.signature === signature(proposal) && usable ? decision.decision : 'needs_review' as const,
      reviewer_id: decision?.reviewer_id, usable};
  });
  const confirmedContours = contourProposals.filter(p => p.review_status === 'reviewer_confirmed');
  const displayedContours = contourProposals.filter(p => p.usable && p.review_status !== 'rejected');
  function reviewContour(contourId: string, reviewer: string, decision: 'reviewer_confirmed' | 'rejected') {
    const proposal = proposals.find(p => p.contour_id === contourId);
    if (!proposal || !reviewer.trim() || !contourProposals.find(p => p.contour_id === contourId)?.usable) return;
    setContourDecisions(values => ({...values, [contourId]: {signature: signature(proposal), decision, reviewer_id: reviewer.trim()}}));
  }
  const regionData = {width: image.width, height: image.height, masks: exclusion.masks ?? []};
  const visualization = {...POLYGON_STYLE, mode: 'geometric_polygon_overlay', follow_up_months: months,
    image_pixels_modified: false, synthetic_image_generated: false, experimental_only: true, clinical_validation: false,
    tooth_exclusion_status: exclusion.status, tooth_exclusion_note: 'Predicted tooth silhouettes with a one-pixel guard; not expert-verified anatomy',
    bone_line_model_status: contourReview?.bone_line_model_status ?? 'unavailable', contours: contourProposals,
    reviewer_confirmation_optional: true, automatic_unverified_overlays: true,
    untreated_timeline_months: UNTREATED_TIMELINE_MONTHS,
    untreated_region_count: exclusion.status === 'ready' ? displayedContours.filter(c => (contourRegion(c, projected, 'untreated', regionData)?.depth ?? 0) > 0).length : 0,
    treated_region_count: exclusion.status === 'ready' ? displayedContours.filter(c => (contourRegion(c, projected, 'treated', regionData)?.depth ?? 0) > 0).length : 0};

  function editSurface(surfaceId: string, marks: Marks) {
    setSelectedSurface(surfaceId);
    setEdits(values => ({...values, [keyOf(selectedTooth, surfaceId)]: {landmarks: marks, confirmed: false, reviewer_id: ''}}));
  }
  function confirm(reviewer: string) {
    if (!selected || !reviewer.trim() || !selected.landmarks || projectedRbl(selected.landmarks) === null) return;
    setEdits(values => ({...values, [keyOf(selectedTooth, selected.surface_id)]: {landmarks: selected.landmarks!, confirmed: true, reviewer_id: reviewer.trim()}}));
  }
  function addManual(value: Awaited<ReturnType<typeof measureLocalizedRbl>>) {
    const toothId = `manual-${manualTeeth.length + 1}`;
    setManualTeeth(values => [...values, {...value, tooth_id: toothId, bbox: value.crop_box,
      surfaces: value.surfaces.map(s => ({...s, review_status: 'automatic_gates_passed', landmark_reliability: 'acceptable'}))}]);
    setSelectedTooth(toothId); setSelectedSurface('');
  }
  return {image, batch, teeth, tooth, selected, toothSurfaces, selectedTooth, setSelectedTooth, setSelectedSurface, measurements: liveSurfaces,
    months, setMonths, showLandmarks, setShowLandmarks, exclusion, visualization, contourProposals, confirmedContours, displayedContours, reviewContour,
    contourReview, contourLoading, contourExplanation, canTraceContour, refreshContours: () => setContourRetry(v => v + 1),
    root, setRoot, rootMm, result, projected, current, timeline, error, editSurface, confirm, addManual,
    selectedEdit: selected ? edits[keyOf(selectedTooth, selected.surface_id)] : undefined};
}

export type PeriapicalProgression = ReturnType<typeof usePeriapicalProgression>;

export function ProgressionPanelFigure({progression: p, scenario}: {progression: PeriapicalProgression; scenario: 'treated' | 'untreated'}) {
  return <div className="co-figs-wrap pl-progression-area">
    {scenario === 'untreated' && <div className="pl-progression-controls">
      <p><b>Experimental simulation.</b> The four timelines use the same uploaded radiograph and the existing untreated progression rates. These are simulated scenarios, not follow-up scans or clinically validated patient predictions.</p>
      <label className="pl-landmark-toggle"><input type="checkbox" checked={p.showLandmarks} onChange={e => p.setShowLandmarks(e.target.checked)}/>Show Landmarks</label>
      <label>Assumed root length for simulation (mm)<input type="number" min={ASSUMED_ROOT_LENGTH_MM.minimum} max={ASSUMED_ROOT_LENGTH_MM.maximum} step="0.1" value={p.root} aria-invalid={p.rootMm === null} onChange={e => p.setRoot(e.target.value)}/></label>
      <p className="co-landmark-note">Default 13 mm; allowed illustrative range 8â€“25 mm. This is an assumed scenario denominator, not a measured patient root length or a universal anatomical range.</p>
      {p.rootMm === null && <p className="save-error" role="alert">Enter an illustrative root length between 8 and 25 mm. Numerical progression is withheld for invalid assumptions.</p>}
      {p.error && <p className="save-error" role="alert">{p.error}</p>}
    </div>}
    {scenario === 'untreated' && <InlineContourReview progression={p}/>}
    {scenario === 'untreated' ? <UntreatedTimeline progression={p}/> : <TreatedTimeline progression={p}/>}
    {scenario === 'untreated' && <details className="pl-original-comparison"><summary>Original radiograph for comparison</summary>
      <ProgressionRadiograph image={p.image} surfaces={[]} scenario="treated" months={0} showLandmarks={false} originalComparison/>
    </details>}
    {scenario === 'untreated' && <AdvancedUntreatedScenario progression={p}/>}
    {scenario === 'untreated' && (p.result ? <p className="co-landmark-note">{p.projected.length} eligible RBL surfaces; {p.displayedContours.length} image-guided interproximal spaces displayed automatically, {p.confirmedContours.length} reviewer-confirmed. Unconfirmed curves and their red overlays are experimental and unverified. Edited measurements retain their existing review safeguards.</p>
      : <p className="co-landmark-note">No projection is displayed until complete, reliable landmarks and a valid assumed physical root length are available. Review a rejected tooth in Structural Analysis Results.</p>)}
    {scenario === 'untreated' && p.current && <ProgressionGraph surface={p.current} months={p.months}/>
    }
    {scenario === 'untreated' && p.result && p.projected.length > 0 && <button className="secondary-btn" type="button" onClick={() => downloadBlob(new Blob([JSON.stringify({...p.result, untreated_timeline: p.timeline.map(t => t.result), radiographic_visualization: p.visualization}, null, 2)], {type: 'application/json'}), `${p.image.imageId}-experimental-progression.json`)}>Export experimental progression JSON</button>}
  </div>;
}

function TreatedTimeline({progression:p}: {progression:PeriapicalProgression}) {
  return <>
    <section className="pl-treated-timeline" aria-label="Treated radiographic progression timeline">
      <p className="co-landmark-note"><b>Standard Treated Scenario.</b> Experimental assumed stabilization at the existing treated rate. The baseline is maintained; this scenario does not imply bone regeneration or guaranteed treatment success.</p>
      <div className="pl-progression-legend"><Key color="#2ee6a6">Green: Current estimated alveolar bone contour</Key></div>
      <p className="co-landmark-note">{p.current ? `RBL values refer to tooth ${p.current.tooth_id}, ${p.current.surface_id}.` : 'RBL values for the selected tooth are unavailable.'} The images use the same dimensions, orientation and zoom as the untreated timeline. Unconfirmed contours remain experimental and unverified; the existing optional verification and Show Landmarks control apply to both scenarios.</p>
      <div className="pl-timeline-grid">{p.timeline.map(t=>{
        const selected=t.surfaces.find(s=>s.tooth_id===p.selectedTooth && (!p.selected || s.surface_id===p.selected.surface_id));
        return <article className="pl-timeline-card" key={t.months} data-treated-month={t.months}>
          <h6>{t.months} Months ({t.months/12} {t.months===12 ? 'Year' : 'Years'})</h6>
          <ProgressionRadiograph image={p.image} surfaces={t.surfaces} contours={p.displayedContours} scenario="treated" months={t.months} showLandmarks={p.showLandmarks} exclusion={p.exclusion} compact contourMessage={p.contourExplanation}/>
          <dl className="pl-timeline-values">
            <div><dt>Baseline RBL</dt><dd data-metric="baseline">{selected ? `${selected.current_rbl_percent.toFixed(2)}%` : 'Not assessable'}</dd></div>
            <div><dt>Simulated remaining RBL</dt><dd data-metric="remaining">{selected ? `${selected.treated.rbl_percent.toFixed(2)}%` : 'Not assessable'}</dd></div>
            <div><dt>Simulated RBL reduction</dt><dd data-metric="reduction">{selected ? `${(selected.current_rbl_percent-selected.treated.rbl_percent).toFixed(2)} pp` : 'Not assessable'}</dd></div>
          </dl>
        </article>;
      })}</div>
    </section>
    <AdvancedRegenerativeScenario progression={p}/>
  </>;
}

function AdvancedRegenerativeScenario({progression:p}: {progression:PeriapicalProgression}) {
  const [open,setOpen]=useState(false);
  const data={width:p.image.width,height:p.image.height,masks:p.exclusion.masks ?? []};
  const range=(values:number[],unit='%')=>{
    if (!values.length) return 'Not rendered';
    const low=Math.min(...values).toFixed(2),high=Math.max(...values).toFixed(2);
    return `${low===high ? low : low+'â€“'+high}${unit}`;
  };
  return <details className="pl-regenerative-scenario" onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>Advanced Regenerative Scenario â€” hypothetical recovery</summary>
    {open && <section aria-label="Advanced hypothetical regeneration demonstration">
      <p className="co-landmark-note"><b>Experimental regeneration demonstration, not a guaranteed treatment outcome.</b> The 25%, 50%, 75% and 100% levels describe fractions of the recoverable distance; they are not assigned to years. They do not change either time-based scenario.</p>
      <p className="co-landmark-note">Illustrative healthy target: {HEALTHY_BONE_TARGET.cej_offset_mm} mm apical to the CEJ, subject to dental expert review. Literature describes an average near 2 mm with variation of 1â€“3 mm; this is not a patient-specific target. The conversion uses the existing {p.rootMm ?? 'invalid'} mm root-length assumption, which is unmeasured. <a href={HEALTHY_BONE_TARGET.source_url} target="_blank" rel="noreferrer">Target assumption source</a>.</p>
      <div className="pl-progression-legend"><Key color="#2ee6a6">Green: Current estimated alveolar bone contour</Key><Key color="#3b82f6">Blue: Hypothetical regenerated bone</Key><Key color="#fff" hollow>Dashed white: Illustrative healthy target</Key></div>
      <p className="co-landmark-note">Numbers describe the actual rendered contour endpoints. Gaps already at or above the target, or lacking a complete supported root-mask corridor, stay withheld. Unconfirmed contours and recovery overlays are experimental and unverified.</p>
      <div className="pl-timeline-grid">{RECOVERY_LEVELS.map(percent=>{
        const assessments=p.displayedContours.map(contour=>({contour,...assessRecoveryRegion(contour,p.projected,data,percent,HEALTHY_BONE_TARGET.cej_offset_mm)}));
        const regions=p.exclusion.status==='ready' ? assessments.flatMap(a=>a.region && a.region.depth>0 ? [a.region] : []) : [];
        return <article className="pl-timeline-card" key={percent} data-recovery-level={percent}>
          <h6>{percent}% Recovery</h6>
          <ProgressionRadiograph image={p.image} surfaces={p.projected} contours={p.displayedContours} scenario="treated" months={0} recoveryPercent={percent} showLandmarks={p.showLandmarks} exclusion={p.exclusion} compact contourMessage={p.contourExplanation}/>
          <dl className="pl-timeline-values">
            <div><dt>Baseline RBL</dt><dd data-metric="recovery-baseline">{range(regions.flatMap(r=>r.baselineRblPercent))}</dd></div>
            <div><dt>Simulated remaining RBL</dt><dd data-metric="recovery-remaining">{range(regions.flatMap(r=>r.renderedRblPercent))}</dd></div>
            <div><dt>Simulated RBL reduction</dt><dd data-metric="recovery-reduction">{range(regions.flatMap(r=>r.baselineRblPercent.map((v,i)=>v-r.renderedRblPercent[i])),' pp')}</dd></div>
            <div><dt>Hypothetical recovery</dt><dd>{percent}%</dd></div>
          </dl>
          <details className="co-landmark-note"><summary>Recovery depths and withheld regions</summary><ul>{assessments.map(a=><li key={a.contour.contour_id}>{a.contour.contour_id}: {a.region && a.region.depth>0 && p.exclusion.status==='ready' ? `remaining endpoint RBL ${a.region.renderedRblPercent.map(v=>v.toFixed(2)+'%').join(' / ')}.` : a.reason || p.exclusion.error || 'Tooth exclusion is not ready.'}</li>)}</ul>{!assessments.length && <p>{p.contourExplanation}</p>}</details>
          {!regions.length && <p className="co-landmark-note" role="status">No blue recovery region rendered. {[...new Set(assessments.map(a=>a.reason).filter(Boolean))].join(' ')}</p>}
        </article>;
      })}</div>
    </section>}
  </details>;
}

function AdvancedUntreatedScenario({progression: p}: {progression: PeriapicalProgression}) {
  const [open, setOpen] = useState(false);
  const data = {width: p.image.width, height: p.image.height, masks: p.exclusion.masks ?? []};
  const formatRange = (values: number[]) => {
    if (!values.length) return 'Not rendered';
    const low = Math.min(...values).toFixed(2), high = Math.max(...values).toFixed(2);
    return low === high ? `${low}%` : `${low}â€“${high}%`;
  };
  return <details className="pl-advanced-scenario" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary>Advanced Untreated Scenario â€” hypothetical severity targets</summary>
    {open && <section aria-label="Advanced hypothetical severity demonstration">
      <p className="co-landmark-note"><b>Illustrative severity demonstration only.</b> Targets of 40%, 60%, 80% and 95% RBL are hypothetical levels, not outcomes at 12, 24, 36 or 60 months. They do not change the time-based calculations, progression rates or clinical assessment. The green estimated baseline stays fixed. Unconfirmed contours and overlays remain experimental and unverified.</p>
      <p className="co-landmark-note">Rendered endpoint RBL is calculated from each polygon's actual position along its associated CEJ-to-apex axis. Missing root-mask boundaries, crossing geometry or an exceeded apex plane withhold the affected region; a requested target is never reported as rendered when it is withheld.</p>
      <div className="pl-timeline-grid">
        {ADVANCED_RBL_TARGETS.map(target => {
          const assessments = p.displayedContours.map(contour => ({contour, ...assessContourRegion(contour, p.projected, 'untreated', data, target)}));
          const regions = p.exclusion.status === 'ready' ? assessments.flatMap(a => a.region && a.region.depth > 0 ? [a.region] : []) : [];
          return <article className="pl-timeline-card" key={target} data-severity-target={target}>
            <h6>Target RBL: {target}%</h6>
            <ProgressionRadiograph image={p.image} surfaces={p.projected} contours={p.displayedContours} scenario="untreated" months={0} targetRblPercent={target} showLandmarks={p.showLandmarks} exclusion={p.exclusion} compact contourMessage={p.contourExplanation}/>
            <dl className="pl-timeline-values">
              <div><dt>Contour baseline RBL</dt><dd>{formatRange(regions.flatMap(r => r.baselineRblPercent))}</dd></div>
              <div><dt>Rendered endpoint RBL</dt><dd data-metric="rendered-severity">{formatRange(regions.flatMap(r => r.renderedRblPercent))}</dd></div>
            </dl>
            <details className="co-landmark-note"><summary>Rendered depths and withheld regions</summary>
              <ul>{assessments.map(a => <li key={a.contour.contour_id}>{a.contour.contour_id}: {a.region && a.region.depth > 0 && p.exclusion.status === 'ready' ? `rendered endpoint RBL ${a.region.renderedRblPercent.map(v => v.toFixed(2) + '%').join(' / ')}.` : a.reason || p.exclusion.error || 'Tooth exclusion is not ready.'}</li>)}</ul>
              {!assessments.length && <p>{p.contourExplanation}</p>}
            </details>
            {!regions.length && <p className="co-landmark-note" role="status">No red region rendered at this target. {assessments.map(a => a.reason).filter(Boolean).join(' ')}</p>}
          </article>;
        })}
      </div>
    </section>}
  </details>;
}

function UntreatedTimeline({progression: p}: {progression: PeriapicalProgression}) {
  const unverified = p.displayedContours.filter(c => c.review_status !== 'reviewer_confirmed').length;
  return <section className="pl-untreated-timeline" aria-label="Untreated radiographic progression timeline">
    <div className="pl-progression-legend" aria-label="Shared progression legend">
      <Key color="#2ee6a6">Green: Estimated baseline bone contour</Key>
      <Key color="#ef4444">Red: Simulated additional bone loss</Key>
    </div>
    <p className="co-landmark-note" role="status">{unverified ? `${unverified} automatically proposed contours and their progression overlays are experimental and unverified.` : p.displayedContours.length ? 'Displayed contours are reviewer-confirmed; the progression remains an experimental simulation.' : p.contourLoading ? 'Tracing image-guided contoursâ€¦' : p.contourExplanation} Reviewer confirmation is optional and does not establish clinical validity.</p>
    <p className="co-landmark-note">{p.current ? `RBL values below refer to tooth ${p.current.tooth_id}, ${p.current.surface_id}. The overlays include all eligible surfaces.` : 'RBL values for the selected tooth are unavailable. Other eligible surfaces may still be displayed.'} Additional loss is shown in percentage points (pp). The green baseline is identical in every card.</p>
    {!!p.contourReview?.rejected_pairs?.length && <details className="pl-withheld-regions"><summary>Withheld anatomical regions</summary>
      <ul>{p.contourReview.rejected_pairs.map((pair, i) => <li key={i}>Teeth {pair.tooth_ids.join(' / ')}: {contourReason({...p.contourReview!, proposals: [], reason: pair.reason, rejected_pairs: []})}</li>)}</ul>
    </details>}
    <div className="pl-timeline-grid">
      {p.timeline.map(t => {
        const selected = t.surfaces.find(s => s.tooth_id === p.selectedTooth && (!p.selected || s.surface_id === p.selected.surface_id));
        return <article className="pl-timeline-card" key={t.months} data-timeline-month={t.months}>
          <h6>{t.months} Months ({t.months / 12} {t.months === 12 ? 'Year' : 'Years'})</h6>
          <ProgressionRadiograph image={p.image} surfaces={t.surfaces} contours={p.displayedContours} scenario="untreated" months={t.months} showLandmarks={p.showLandmarks} exclusion={p.exclusion} compact
            contourMessage={p.contourExplanation}/>
          <dl className="pl-timeline-values">
            <div><dt>Baseline RBL</dt><dd data-metric="baseline">{selected ? `${selected.current_rbl_percent.toFixed(2)}%` : 'Not assessable'}</dd></div>
            <div><dt>Simulated RBL</dt><dd data-metric="simulated">{selected ? `${selected.untreated.rbl_percent.toFixed(2)}%` : 'Not assessable'}</dd></div>
            <div><dt>Estimated additional bone loss</dt><dd data-metric="additional">{selected ? `+${(selected.untreated.rbl_percent - selected.current_rbl_percent).toFixed(2)} pp` : 'Not assessable'}</dd></div>
          </dl>
        </article>;
      })}
    </div>
  </section>;
}

function InlineContourReview({progression: p}: {progression: PeriapicalProgression}) {
  const [identity, setIdentity] = useState(''), [reviewer, setReviewer] = useState('');
  const contour = p.contourProposals.find(c => c.contour_id === identity) ?? p.contourProposals[0];
  if (!contour) return <div className="pl-inline-contour-review" role="status">
    <p>{p.contourLoading ? 'Generating an image-guided contour proposalâ€¦' : p.contourExplanation}</p>
    {p.canTraceContour && <button type="button" className="secondary-btn" disabled={p.contourLoading} onClick={p.refreshContours}>Retry contour proposal</button>}
  </div>;
  return <details className="pl-inline-contour-review"><summary>Optional contour verification</summary>
    <label>Review displayed bone contour<select aria-label="Choose progression bone contour" value={contour.contour_id} onChange={e => setIdentity(e.target.value)}>
      {p.contourProposals.map(c => <option key={c.contour_id} value={c.contour_id}>{c.contour_id}: {c.review_status.replace(/_/g, ' ')}</option>)}
    </select></label>
    <p>Green baselines and red progression polygons are displayed automatically for valid image-guided proposals. Unconfirmed overlays are experimental and unverified; confirmation is optional. Reject an inaccurate contour to remove its overlays.</p>
    <label>Progression contour reviewer ID<input aria-label="Progression contour reviewer ID" value={reviewer} onChange={e => setReviewer(e.target.value)} autoComplete="off"/></label>
    <button type="button" className="secondary-btn" disabled={!reviewer.trim() || !contour.usable || contour.review_status === 'reviewer_confirmed'} onClick={() => p.reviewContour(contour.contour_id, reviewer, 'reviewer_confirmed')}>Confirm displayed contour</button>
    <button type="button" className="secondary-btn" disabled={!reviewer.trim() || !contour.usable} onClick={() => p.reviewContour(contour.contour_id, reviewer, 'rejected')}>Reject displayed contour</button>
    {!contour.usable && <p role="status">Review the edited landmarks in Structural Analysis Results before confirming a regenerated contour.</p>}
  </details>;
}

export function LocalizedLandmarkReview({progression: p, imageFile}: {progression: PeriapicalProgression; imageFile?: File}) {
  const [manual, setManual] = useState(false), [placing, setPlacing] = useState<keyof Marks | null>(null);
  const [partial, setPartial] = useState<Partial<Marks>>({});
  const [reviewer, setReviewer] = useState(''), [error, setError] = useState(''), [loading, setLoading] = useState(false);
  const [contourId, setContourId] = useState(''), [contourReviewer, setContourReviewer] = useState('');
  const contour = p.contourProposals.find(c => c.contour_id === contourId) ?? p.contourProposals[0];
  const [box, setBox] = useState<number[] | null>(null);
  const anchor = useRef<[number, number] | null>(null), drag = useRef<keyof Marks | null>(null);
  const placementTarget = useRef('reviewer-surface-1');
  const selected = p.selected;
  useEffect(() => {setPlacing(null); setPartial({}); setError('');}, [p.selectedTooth]);
  const point = (event: PointerEvent<SVGSVGElement>): [number, number] => {
    const matrix = event.currentTarget.getScreenCTM();
    if (!matrix) return [0, 0];
    const xy = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    return [Math.max(0, Math.min(p.image.width, xy.x)), Math.max(0, Math.min(p.image.height, xy.y))];
  };
  const colors = {cej: '#2ee6a6', crest: '#ffb020', apex: '#ef5cff'};
  const marks = placing ? partial : selected?.landmarks;
  const unit = Math.max(p.image.width, p.image.height) / 600;
  async function measureCrop() {
    if (!box || !imageFile) return;
    setLoading(true); setError('');
    try {p.addManual(await measureLocalizedRbl(p.image.imageId, imageFile, box)); setManual(false); setBox(null);}
    catch (e) {setError(e instanceof Error ? e.message : String(e));}
    finally {setLoading(false);}
  }
  return <div className="co-landmark-review pl-localized-editor">
    <p className="co-landmark-note">{p.batch?.detected_tooth_count ?? p.teeth.length} teeth detected; {p.batch?.processed_crop_count ?? 0} automatic crops; {p.batch?.valid_surface_count ?? 0} model-gated RBL surfaces. Select a tooth to inspect it; valid measurements proceed automatically.</p>
    <label className="co-tooth-selector">Choose detected tooth<select value={p.selectedTooth} onChange={e => {p.setSelectedTooth(e.target.value); p.setSelectedSurface('');}} aria-label="Choose tooth for progression landmark review">{p.teeth.map(t => <option key={t.tooth_id} value={t.tooth_id}>Detected tooth {t.tooth_id}{t.surfaces.length ? ` (${t.surfaces.length} surfaces)` : ' (not assessable)'}</option>)}</select></label>
    {p.toothSurfaces.length > 1 && <label>Review surface<select aria-label="Review surface" value={selected?.surface_id ?? ''} onChange={e => p.setSelectedSurface(e.target.value)}>{p.toothSurfaces.map(s => <option key={s.surface_id}>{s.surface_id}</option>)}</select></label>}
    <figure className="co-fig"><div className="co-frame pl-landmark-frame"><svg viewBox={`0 0 ${p.image.width} ${p.image.height}`} role="img" aria-label="Detected teeth and localized landmark review" className="pl-landmark-editor"
      onPointerDown={e => {
        if (e.button !== 0) return;
        if (placing) {
          const next = {...partial, [placing]: point(e)}; setPartial(next);
          setPlacing(placing === 'cej' ? 'crest' : placing === 'crest' ? 'apex' : null);
          if (next.cej && next.crest && next.apex) p.editSurface(placementTarget.current, next as Marks);
        } else if (manual) {anchor.current = point(e); e.currentTarget.setPointerCapture(e.pointerId); setBox(null);}
      }} onPointerMove={e => {
        const xy = point(e);
        if (drag.current && selected?.landmarks) p.editSurface(selected.surface_id, {...selected.landmarks, [drag.current]: xy});
        else if (anchor.current) setBox([Math.min(anchor.current[0], xy[0]), Math.min(anchor.current[1], xy[1]), Math.max(anchor.current[0], xy[0]), Math.max(anchor.current[1], xy[1])]);
      }} onPointerUp={() => {anchor.current = null; drag.current = null;}} onPointerCancel={() => {anchor.current = null; drag.current = null;}}>
      <image href={p.image.src} width={p.image.width} height={p.image.height}/>
      {p.teeth.map(t => <rect key={t.tooth_id} x={t.bbox[0]} y={t.bbox[1]} width={t.bbox[2] - t.bbox[0]} height={t.bbox[3] - t.bbox[1]} fill="none" stroke={t.tooth_id === p.selectedTooth ? '#2ee6a6' : '#90a69b'} strokeWidth={2 * unit}/>)}
      {contour && contour.review_status !== 'rejected' && <polyline points={contour.points.map(p => p.join(',')).join(' ')} fill="none" stroke="#2ee6a6" strokeWidth={1.5 * unit} pointerEvents="none"/>}
      {box && <rect x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]} fill="none" stroke="#fff" strokeWidth={2 * unit}/>}
      {marks && (Object.keys(marks) as Array<keyof Marks>).map(mark => <circle key={mark} cx={marks[mark]![0]} cy={marks[mark]![1]} r={5 * unit} fill={colors[mark]} stroke="#111" strokeWidth={unit} style={{cursor: 'grab'}} onPointerDown={e => {e.stopPropagation(); drag.current = mark; e.currentTarget.ownerSVGElement?.setPointerCapture(e.pointerId);}}><title>{mark}</title></circle>)}
    </svg></div><figcaption>CEJ: green. Crest: amber. Apex: purple. Coordinates remain in original-image pixels.</figcaption></figure>
    {!selected && <p role="status">Not assessable: {p.tooth?.reason?.replace(/_/g, ' ') || 'no complete CEJ/crest/apex association'}. Other eligible teeth may still proceed.</p>}
    {selected && <p className="co-landmark-note">Tooth {selected.tooth_id}, {selected.surface_id}: {selected.rbl_percent === null ? 'not assessable' : `${selected.rbl_percent.toFixed(2)}% projected-distance RBL`}. {selected.review_status === 'automatic_gates_passed' ? 'Model gates passed; not individually dentist-verified.' : selected.review_status === 'reviewer_confirmed' ? 'Individually reviewer-confirmed.' : 'Correction pending confirmation; excluded from progression.'}</p>}
    <details className="pl-contour-review" open><summary>Interproximal bone contour review</summary>
      <p>Continuous green paths are image-guided proposals, not confirmed anatomy. Geometrically valid proposals automatically drive experimental red progression polygons. Optional reviewer confirmation records verification; reject an inaccurate path to remove its overlays.</p>
      {contour ? <>
        <label>Choose bone contour proposal<select aria-label="Choose bone contour proposal" value={contour.contour_id} onChange={e => setContourId(e.target.value)}>{p.contourProposals.map(c => <option key={c.contour_id} value={c.contour_id}>{c.contour_id}: {c.review_status.replace(/_/g, ' ')}</option>)}</select></label>
        <p role="status">Contour status: {contour.review_status.replace(/_/g, ' ')}. Image-edge support: {(contour.evidence.supported_fraction * 100).toFixed(0)}% (heuristic, not anatomical accuracy).</p>
        <label>Contour reviewer ID<input aria-label="Contour reviewer ID" value={contourReviewer} onChange={e => setContourReviewer(e.target.value)}/></label>
        <button type="button" className="secondary-btn" disabled={!contourReviewer.trim() || !contour.usable} onClick={() => p.reviewContour(contour.contour_id, contourReviewer, 'reviewer_confirmed')}>Confirm bone contour</button>
        <button type="button" className="secondary-btn" disabled={!contourReviewer.trim() || !contour.usable} onClick={() => p.reviewContour(contour.contour_id, contourReviewer, 'rejected')}>Reject bone contour</button>
      </> : <p role="status">{p.contourLoading ? 'Tracing the image-guided contourâ€¦' : p.contourExplanation} Numerical scenarios remain separate from contour availability.</p>}
    </details>
    <details><summary>Landmark correction and manual crop fallback</summary>
      <p>Do not place an apex that is not visible. Missing anatomy stays not assessable. Manual coordinates are separate from model proposals.</p>
      <button type="button" className="secondary-btn" disabled={!p.tooth} onClick={() => {placementTarget.current = selected?.surface_id ?? 'reviewer-surface-1'; if (selected?.landmarks) p.editSurface(selected.surface_id, selected.landmarks); setPartial({}); setPlacing('cej');}}>Place reviewer landmarks</button>
      {placing && <p role="status">Click to place {placing === 'cej' ? 'CEJ' : placing === 'crest' ? 'bone crest' : 'associated root apex'}.</p>}
      {p.selectedEdit && !p.selectedEdit.confirmed && <div className="pl-correction-confirm"><label>Reviewer ID<input value={reviewer} onChange={e => setReviewer(e.target.value)}/></label><button className="secondary-btn" type="button" disabled={!reviewer.trim() || selected?.rbl_percent === null} onClick={() => p.confirm(reviewer)}>Confirm corrected landmarks</button></div>}
      {imageFile && <><button className="secondary-btn" type="button" onClick={() => {setManual(v => !v); setBox(null);}}>Manual crop fallback</button>{manual && <p>Drag a single-tooth rectangle in the image above, including the CEJ, crest, apex and a margin. <button type="button" className="secondary-btn" disabled={!box || loading} onClick={() => void measureCrop()}>{loading ? 'Measuring...' : 'Measure fallback crop'}</button></p>}</>}
      {error && <p className="save-error" role="alert">{error}</p>}
    </details>
  </div>;
}
