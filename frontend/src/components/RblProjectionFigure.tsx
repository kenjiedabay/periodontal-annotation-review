import {useId} from 'react';
import type {ContourProposal, OverlayImage, ProjectedSurface} from '../lib/rblScenarios';
import {POLYGON_STYLE, HEALTHY_BONE_TARGET} from '../lib/rblPolygons';
import {contourRegion, contourVerified, assessContourRegion, assessRecoveryRegion} from '../lib/rblInterproximal';
import type {ToothExclusion} from '../lib/useToothExclusion';
import {Radiograph, Key} from './clinicalFigures';

function ProgressionLayers({image, surfaces, contours, scenario, months, exclusion, showLandmarks, unit, targetRblPercent, recoveryPercent}: {
  image: OverlayImage; surfaces: ProjectedSurface[]; contours: ContourProposal[]; scenario: 'treated' | 'untreated'; months: number;
  exclusion?: ToothExclusion; showLandmarks: boolean; unit: number; targetRblPercent?: number; recoveryPercent?: number;
}) {
  const maskId = 'bone-' + useId().replace(/:/g, '');
  const data = {width: image.width, height: image.height, masks: exclusion?.masks ?? []};
  const baselines = contours.filter(c => c.review_status !== 'rejected');
  const assessments = exclusion?.status === 'ready' ? contours.map(c => ({contour:c, ...(recoveryPercent === undefined ? {...assessContourRegion(c,surfaces,scenario,data,targetRblPercent),healthy:null} : assessRecoveryRegion(c,surfaces,data,recoveryPercent,HEALTHY_BONE_TARGET.cej_offset_mm))})) : [];
  const withheld = new Map(assessments.map(a=>[a.contour.contour_id,a.reason]));
  const regions = assessments.flatMap(a=>a.region && a.region.depth>0 ? [a.region] : []);
  const points = (ps: [number, number][]) => ps.map(p => p.join(',')).join(' ');
  return <g data-scenario={scenario} data-projection-mode={recoveryPercent !== undefined ? 'hypothetical_regeneration' : targetRblPercent === undefined ? 'time_based' : 'hypothetical_severity'}>
    {exclusion?.status === 'ready' && <>
      <defs><mask id={maskId} maskUnits="userSpaceOnUse" x="0" y="0" width={image.width} height={image.height} style={{maskType: 'alpha'}}>
        <image href={exclusion.src} width={image.width} height={image.height}/>
      </mask></defs>
      <g mask={'url(#' + maskId + ')'} opacity={POLYGON_STYLE.opacity} fill={recoveryPercent === undefined ? '#ef4444' : '#3b82f6'} stroke="none" data-highlight-layer>
        {(months > 0 || targetRblPercent !== undefined || recoveryPercent !== undefined) && regions.map(g => <polygon key={g.contour.contour_id} points={points(g.points)} data-level={recoveryPercent === undefined ? 'future-region' : 'recovery-region'}
          data-contour-id={g.contour.contour_id} data-top-count={g.top.length} data-future-count={g.future.length} data-depth-pixels={g.depth} data-area-pixels={g.area}
          data-target-rbl={targetRblPercent} data-rendered-rbl={JSON.stringify(g.renderedRblPercent)}
          data-recovery-percent={recoveryPercent} data-baseline-rbl={recoveryPercent === undefined ? undefined : JSON.stringify(g.baselineRblPercent)}
          data-verification={g.experimental_unverified ? 'experimental_unverified' : 'reviewer_confirmed'}>
          <title>{g.contour.contour_id}: {g.experimental_unverified ? 'experimental and unverified image-guided proposal' : 'reviewer-confirmed image-guided proposal'}; {recoveryPercent !== undefined ? `hypothetical ${recoveryPercent}% recovery of the recoverable distance, no timeframe; remaining endpoint RBL ${g.renderedRblPercent.map(v=>v.toFixed(2)).join(' / ')}%` : targetRblPercent === undefined ? `simulated progression at ${months} months` : `hypothetical ${targetRblPercent}% RBL target, no associated timeframe; rendered root endpoints ${g.renderedRblPercent.map(v => v.toFixed(2)).join(' / ')}%`}.</title>
        </polygon>)}
      </g>
      {recoveryPercent !== undefined && <g mask={'url(#'+maskId+')'}>{assessments.map(a=>a.healthy && <polyline key={a.contour.contour_id} points={points(a.healthy)} fill="none" stroke="#fff" strokeWidth={.65*unit} strokeDasharray={`${2*unit} ${2*unit}`} data-level="healthy-target"><title>Illustrative healthy target, {HEALTHY_BONE_TARGET.cej_offset_mm} mm apical to CEJ using the assumed root length; subject to dental expert review.</title></polyline>)}</g>}
    </>}
    {baselines.map(c => <polyline key={c.contour_id} points={points(c.points)} fill="none" stroke="#2ee6a6"
      strokeWidth={.75 * unit} strokeLinecap="round" strokeLinejoin="round" data-level="baseline" data-contour-id={c.contour_id}
      data-verification={contourVerified(c) ? 'reviewer_confirmed' : 'experimental_unverified'}>
      <title>{c.contour_id}: continuous image-guided baseline; {contourVerified(c) ? 'optionally reviewer-confirmed' : 'experimental and unverified'}. {withheld.get(c.contour_id) ? `${recoveryPercent === undefined ? 'No red region' : 'No recovery region'}: ${withheld.get(c.contour_id)}` : ''}</title>
    </polyline>)}
    {showLandmarks && (months > 0 || targetRblPercent !== undefined || recoveryPercent !== undefined) && surfaces.map(s => <g key={s.tooth_id + '/' + s.surface_id}>
      <circle cx={s.original.cej[0]} cy={s.original.cej[1]} r={1.8 * unit} fill="#3bb9ff"><title>CEJ</title></circle>
      <circle cx={s.original.apex[0]} cy={s.original.apex[1]} r={1.8 * unit} fill="#ef5cff"><title>Root apex</title></circle>
      <circle cx={s.original.crest[0]} cy={s.original.crest[1]} r={1.8 * unit} fill="#ffb020"><title>Measured crest point</title></circle>
    </g>)}
  </g>;
}

export function ProgressionRadiograph({image, surfaces, contours = [], scenario, months, exclusion, showLandmarks = false, originalComparison = false, contourMessage, compact = false, targetRblPercent, recoveryPercent}: {
  image: OverlayImage; surfaces: ProjectedSurface[]; contours?: ContourProposal[]; scenario: 'treated' | 'untreated'; months: number;
  exclusion?: ToothExclusion; showLandmarks?: boolean; originalComparison?: boolean; contourMessage?: string; compact?: boolean; targetRblPercent?: number; recoveryPercent?: number;
}) {
  const data = {width: image.width, height: image.height, masks: exclusion?.masks ?? []};
  const hasGrowth = recoveryPercent !== undefined ? contours.some(c=>(assessRecoveryRegion(c,surfaces,data,recoveryPercent,HEALTHY_BONE_TARGET.cej_offset_mm).region?.depth ?? 0)>0) : (months > 0 || targetRblPercent !== undefined) && contours.some(c => (contourRegion(c, surfaces, scenario, data, false, targetRblPercent)?.depth ?? 0) > 0);
  const unverified = contours.some(c => !contourVerified(c));
  const label = originalComparison ? 'Original uploaded radiograph for comparison' : recoveryPercent !== undefined ? `Hypothetical regeneration at ${recoveryPercent}% of recoverable distance; no timeframe` : targetRblPercent !== undefined ? `Hypothetical untreated severity target ${targetRblPercent}% RBL; no timeframe` : (scenario === 'treated' ? 'Treated' : 'Untreated') + ' experimental progression scenario at ' + months + ' months';
  return <div className={'pl-progression-radiograph' + (originalComparison ? ' pl-original-radiograph' : '')} data-mask-status={exclusion?.status ?? 'unavailable'}>
    {!originalComparison && !compact && <div className="pl-progression-legend"><Key color="#2ee6a6">Continuous baseline bone contour</Key>{hasGrowth && <Key color="#ef4444">Simulated interproximal bone-loss region</Key>}</div>}
    <Radiograph src={image.src} width={image.width} height={image.height} label={label}
      badge={compact ? undefined : {text: originalComparison ? 'Original radiograph' : unverified ? 'Experimental and unverified overlay' : 'Experimental progression scenario', tone: 'warn'}}
      tag={compact ? undefined : originalComparison ? 'Original upload; no overlays' : months + ' months; original radiograph with geometric overlays'}>
      {u => originalComparison ? null : <ProgressionLayers image={image} surfaces={surfaces} contours={contours} scenario={scenario} months={months} exclusion={exclusion} showLandmarks={showLandmarks} unit={u} targetRblPercent={targetRblPercent} recoveryPercent={recoveryPercent}/>}
    </Radiograph>
    {!originalComparison && !compact && <p className="co-landmark-note">Experimental progression scenario, not a clinically validated patient prediction. Confirmed image-guided contours are reviewer declarations, not validated bone segmentation. {scenario === 'treated' && !hasGrowth ? 'Treated stabilization retains the estimated baseline.' : 'Red regions follow the computed recession and segmented root boundaries.'}</p>}
    {!originalComparison && !compact && unverified && <p role="status" className="co-landmark-note">Automatically displayed image-guided contours and progression polygons are experimental and unverified. Reviewer confirmation is optional and does not establish clinical validity.</p>}
    {!originalComparison && !contours.length && <p role="status" className="co-landmark-note">{contourMessage || 'No reliable image-guided boundary is available.'} Numerical RBL scenarios remain available when their measurement inputs are valid.</p>}
    {contours.length > 0 && exclusion?.status === 'loading' && <p role="status" className="co-landmark-note">Preparing tooth exclusion.</p>}
    {contours.length > 0 && exclusion?.error && <p role="status" className="co-landmark-note">{exclusion.error} Reviewed baselines and numerical scenarios remain available.</p>}
    {contours.length > 0 && months > 0 && scenario === 'untreated' && !hasGrowth && exclusion?.status === 'ready' && <p className="co-landmark-note">Continuous region withheld where associated root boundaries or valid geometry cannot be resolved.</p>}
  </div>;
}

export function ProgressionGraph({surface, months}: {surface: ProjectedSurface; months: number}) {
  const values = surface.trajectory.flatMap(p => [p.treated_rbl_percent, p.untreated_rbl_percent]);
  const low = Math.max(0, Math.floor(Math.min(...values) - 3)), high = Math.min(100, Math.ceil(Math.max(...values) + 3));
  const x = (m: number) => 48 + m / 60 * 480, y = (v: number) => 24 + (high - v) / Math.max(high - low, 1) * 154;
  const line = (key: 'treated_rbl_percent' | 'untreated_rbl_percent') => surface.trajectory.map(p => `${x(p.time_months)},${y(p[key])}`).join(' ');
  return <figure className="co-fig pl-progression-graph"><figcaption>Numerical progression: tooth {surface.tooth_id}, {surface.surface_id}. Experimental simulation.</figcaption>
    <svg viewBox="0 0 560 220" role="img" aria-label="Numerical treated and untreated RBL progression graph">
      {[low, (low + high) / 2, high].map(v => <g key={v}><line x1="48" x2="528" y1={y(v)} y2={y(v)} stroke="#dbe5e0"/><text x="42" y={y(v) + 4} textAnchor="end">{v.toFixed(1)}%</text></g>)}
      <text x="48" y="14">RBL (% of root length)</text>
      {surface.trajectory.map(p => <text key={p.time_months} x={x(p.time_months)} y="195" textAnchor="middle">{p.time_months}</text>)}
      <text x="280" y="216" textAnchor="middle">Follow-up (months)</text>
      <polyline points={line('untreated_rbl_percent')} fill="none" stroke="#c93b45" strokeWidth="3"/><polyline points={line('treated_rbl_percent')} fill="none" stroke="#218357" strokeWidth="3" strokeDasharray="7 4"/>
      <line x1={x(months)} x2={x(months)} y1="24" y2="178" stroke="#687d76" strokeDasharray="3 4"/>
      <circle cx={x(months)} cy={y(surface.untreated.rbl_percent)} r="4" fill="#c93b45"/><circle cx={x(months)} cy={y(surface.treated.rbl_percent)} r="4" fill="#218357"/>
    </svg>
  </figure>;
}
