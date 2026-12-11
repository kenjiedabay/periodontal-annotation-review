import {useEffect,useState} from 'react';
import type {GingivitisPreviewResponse, UnifiedModelReviewResponse} from '../types';
import type {ClinicalOutputField} from './ModelOutputModule';
import {Bars, BoneLossDiagram, CompareSlider, DataNeeds, Figures, Gauge, ImageFigure, Key, NoFigure, Radiograph, ToothStrip, padBox, type Box} from './clinicalFigures';
import {MGI_STEPS, RBL_BANDS} from './result/Summaries';
import type {BrarResult} from './PipelineReport';
import {LocalizedLandmarkReview, ProgressionPanelFigure, type PeriapicalProgression} from './PeriapicalProgression';

const percent = (v?: number | null) => v === null || v === undefined ? '—' : `${v.toFixed(1)}%`;
const readable = (v?: string | null) => (v || 'not assessable').replace(/_/g, ' ');
const MGI_COLORS = ['#75d5ff', '#69e59b', '#ffd166', '#ff9f43', '#ff5c7a'];
const LM_COLORS: Record<string, string> = {'CEJ-m': '#2ee6a6', 'CEJ-d': '#2ee6a6', 'BL-m': '#ffb020', 'BL-d': '#ffb020', 'RL-m': '#ef5cff', 'RL-d': '#ef5cff', 'RL-c': '#ef5cff', FA: '#3bb9ff', 'FBL-m': '#ff7a45', 'FBL-d': '#ff7a45', ARR: '#ff4d5f'};
const DISPLAY_LANDMARKS = new Set(['CEJ-m','BL-m','CEJ-d','BL-d']);
type PerioTooth=UnifiedModelReviewResponse['connected_perio_kpt']['instances'][number];

function StructuralLandmarkReview({teeth,defaultToothId,src,width,height,boneUrl}:{teeth:PerioTooth[];defaultToothId?:number;src:string;width:number;height:number;boneUrl?:string}){
  const[selectedId,setSelectedId]=useState<number|null>(defaultToothId??teeth[0]?.instance_id??null);
  useEffect(()=>{
    setSelectedId(current=>{
      if(current!==null&&teeth.some(tooth=>tooth.instance_id===current))return current;
      if(defaultToothId!==undefined&&teeth.some(tooth=>tooth.instance_id===defaultToothId))return defaultToothId;
      return teeth[0]?.instance_id??null;
    });
  },[defaultToothId,teeth]);
  const tooth=teeth.find(item=>item.instance_id===selectedId);
  if(!tooth)return <NoFigure title="Landmarks withheld" reason="No detected tooth is available for localized landmark review."/>;
  const eligible=tooth.landmarks.filter(point=>DISPLAY_LANDMARKS.has(point.type));
  const visible=eligible.filter(point=>point.confidence_status==='acceptable'&&point.x!==undefined&&point.y!==undefined);
  const selectedPct=tooth.radiographic_periodontal_guess?.highest_rbl_percent;
  return <div className="co-landmark-review">
    <label className="co-tooth-selector"><span>Choose detected tooth</span><select value={tooth.instance_id} onChange={event=>setSelectedId(Number(event.target.value))} aria-label="Choose tooth for structural landmark review">{teeth.map(item=><option key={item.instance_id} value={item.instance_id}>Detected tooth {item.instance_id}{item.instance_id===defaultToothId?' (review candidate)':''}</option>)}</select></label>
    <Figures legend={<><Key color="#2ee6a6">CEJ</Key><Key color="#ffb020">Bone level</Key></>}>
      <Radiograph src={src} width={width} height={height} label={`Confidence- and geometry-gated landmarks for detected tooth ${tooth.instance_id}`} tag={`Detected tooth ${tooth.instance_id} · ${visible.length}/${eligible.length} passed gates`} focus={padBox((tooth.expanded_bbox??tooth.bbox) as Box,width,height,.2)}>
        {u=><>{boneUrl&&<image href={boneUrl} width={width} height={height} opacity=".7"/>}<rect x={tooth.bbox[0]} y={tooth.bbox[1]} width={tooth.bbox[2]-tooth.bbox[0]} height={tooth.bbox[3]-tooth.bbox[1]} fill="none" stroke="#34ed92" strokeWidth={Math.max(1.5*u,2)}/>{visible.map(point=><circle key={`${tooth.instance_id}-${point.type}`} cx={point.x} cy={point.y} r={Math.max(2.5*u,3)} fill={LM_COLORS[point.type]||'#fff'} stroke="#111" strokeWidth={1.25*u}/>)}</>}
      </Radiograph>
      {selectedPct!==undefined&&<BoneLossDiagram percent={selectedPct}/>}
    </Figures>
    <p className="co-landmark-note">Only confidence- and geometry-gated CEJ/bone-level coordinates are shown. Root and auxiliary channels remain withheld while root class and applicability are unverified.</p>
  </div>;
}

const progressionNeeds = (what: string, baseline: string) => <DataNeeds title="Cannot be drawn yet" items={[
  {label: baseline, have: true},
  {label: `Follow-up ${what} of the same site`, have: false},
  {label: 'Documented follow-up interval', have: false},
  {label: 'Held-out validation set', have: false},
]} />;
const outcomeNeeds = <DataNeeds title="Cannot be drawn yet" items={[
  {label: 'Treatment records', have: false},
  {label: 'Follow-up outcome data', have: false},
  {label: 'Treatment-response model', have: false},
  {label: 'Held-out validation set', have: false},
]} />;

/* Periapical (Perio-KPT RBL) */

export function periapicalFields(review: UnifiedModelReviewResponse, src: string, progression?: PeriapicalProgression, imageFile?: File): ClinicalOutputField[] {
  const r = review.connected_perio_kpt, a = review.full_image_anatomy, o = r.overall_rbl, teeth = r.instances;
  const W = r.width, H = r.height;
  const boneUrl = a?.model_status === 'available' ? a.bone_overlay_url : undefined;
  const cand = o.highest_surface ? teeth.find(t => t.instance_id === o.highest_surface!.instance_id) : undefined;
  const visibleLandmarkCount=teeth.reduce((sum,tooth)=>sum+tooth.landmarks.filter(point=>DISPLAY_LANDMARKS.has(point.type)&&point.confidence_status==='acceptable'&&point.x!==undefined&&point.y!==undefined).length,0);
  const bandIndex = o.best_guess_category ? RBL_BANDS.findIndex(b => o.best_guess_category?.startsWith(b.key)) : -1;
  const interval = o.uncertainty_interval_percent;

  const stripData = teeth.map(t => ({id: t.instance_id, x: (t.bbox[0] + t.bbox[2]) / 2, pct: t.radiographic_periodontal_guess?.highest_rbl_percent ?? null}));
  const surfaceBars = teeth.flatMap(t => (['mesial', 'distal'] as const).flatMap(side => {
    const pct = t.direct_rbl?.[side]?.rbl_percent;
    return pct === null || pct === undefined ? [] : [{label: `Tooth ${t.instance_id} ${side}`, value: pct / 100, text: `${pct.toFixed(1)}%`}];
  })).sort((x, y) => y.value - x.value).slice(0, 5);

  const boxes = (highlight?: number) => teeth.map(t => <rect key={t.instance_id} x={t.bbox[0]} y={t.bbox[1]} width={t.bbox[2] - t.bbox[0]} height={t.bbox[3] - t.bbox[1]} fill="none"
    stroke={t.instance_id === highlight ? '#34ed92' : '#9fb0ab'} strokeWidth={t.instance_id === highlight ? 3 : 1} opacity={t.instance_id === highlight ? 1 : .7} />);
  const layers = (_u: number) => <>{boneUrl && <image href={boneUrl} width={W} height={H} opacity=".7" />}{boxes(cand?.instance_id)}</>;

  return [
    {
      label: 'Disease Status', status: 'withheld', headline: 'Not established',
      value: 'NOT ESTABLISHED — image-derived support-loss evidence does not diagnose periodontitis.',
      figure: <Figures><Radiograph src={src} width={W} height={H} label="Source periapical radiograph" badge={{text: 'Not a diagnosis', tone: 'warn'}} tag="Source image" /></Figures>,
    },
    {
      label: 'Affected Regions', status: cand ? 'withheld' : 'not-produced',
      headline: o.highest_surface ? `Review candidate: tooth ${o.highest_surface.instance_id}, ${o.highest_surface.surface}` : 'Not assessable',
      value: o.highest_surface ? `MODEL-PRIORITIZED REVIEW CANDIDATE — tooth ${o.highest_surface.instance_id}, ${o.highest_surface.surface}, selected by the separate experimental direct-RBL regressor. This is not a confirmed affected site or diagnosis; reviewer confirmation is required.` : 'NOT ASSESSABLE',
      figure: <Figures legend={<><Key color="#34ed92" hollow>Candidate</Key><Key color="#9fb0ab" hollow>Other teeth</Key></>}>
        <Radiograph src={src} width={W} height={H} label="Detected tooth regions" tag={`${teeth.length} detected`}>{() => boxes(cand?.instance_id)}</Radiograph>
        {cand && <Radiograph src={src} width={W} height={H} label={`Zoom on tooth ${cand.instance_id}`} tag="Zoom on candidate" focus={padBox(cand.bbox as Box, W, H)}>{() => boxes(cand.instance_id)}</Radiograph>}
        <ToothStrip teeth={stripData} highlight={cand?.instance_id} />
      </Figures>,
    },
    {
      label: 'Structural Analysis Results', status: visibleLandmarkCount ? 'withheld' : 'not-produced', headline: teeth.length ? `Select from ${teeth.length} detected teeth` : 'Not assessable',
      value: teeth.length?`${visibleLandmarkCount} gated CEJ/bone-level coordinates are available across ${teeth.length} detected teeth. Select one tooth to inspect its visible landmarks.`:'NOT ASSESSABLE — no detected tooth was available for localized landmark review.',
      figure: <StructuralLandmarkReview teeth={teeth} defaultToothId={cand?.instance_id} src={src} width={W} height={H} boneUrl={boneUrl}/>,
    },
    {
      label: 'Severity Level', status: o.best_guess_category ? (o.status === 'acceptable' ? 'measured' : 'withheld') : 'not-produced',
      headline: o.best_guess_category ? `${percent(o.overall_rbl_percent)} · ${readable(o.best_guess_category)}` : 'Not assessable',
      value: `${o.best_guess_category ? `${percent(o.overall_rbl_percent)} · ${readable(o.best_guess_category)}` : 'NOT ASSESSABLE'}. Research bands, not clinical stages. Reliability: ${readable(o.status)}.${interval ? ` Range ${percent(interval[0])}–${percent(interval[1])}.` : ''}`,
      figure: <Figures>
        <Gauge steps={RBL_BANDS.map(b => b.name)} active={bandIndex >= 0 ? bandIndex : null} value={percent(o.overall_rbl_percent)} sub={interval ? `Range ${percent(interval[0])}–${percent(interval[1])}` : undefined} />
        <Bars items={surfaceBars} caption="Highest surface estimates" />
      </Figures>,
    },
    {label: 'Progression Landmark Review', status: progression?.batch ? 'simulation' : 'not-produced',
      headline: 'Separate measurements for experimental scenarios',
      value: 'LocalizedUNetV2 measurements and reviewer corrections initialize progression illustrations only. Original disease, severity and structural-analysis outputs above remain unchanged.',
      figure: progression ? <LocalizedLandmarkReview progression={progression} imageFile={imageFile}/> : progressionNeeds('radiograph', 'Baseline radiograph')},
    {label: 'Estimated Periodontal Progression Without Treatment', layout: 'full-width', status: progression?.projected.length ? 'simulation' : 'not-produced',
      headline: progression?.projected.length ? 'Compare the same radiograph at 12, 24, 36 and 60 months using the existing untreated progression calculation.' : 'Not assessable',
      value: 'Experimental geometric progression illustration over the original uploaded radiograph. Continuous green image-guided baseline contours and full interproximal red polygons display automatically for geometrically valid proposals. Unconfirmed contours and overlays are experimental and unverified; reviewer confirmation is optional. The red region sweeps the complete baseline curve toward the simulated future bone level and excludes detected tooth pixels. Weak boundaries remain unavailable; no generic anatomy or invented continuation is shown. Existing rates, timeframe and clinical assessment outputs are preserved.',
      figure: progression ? <ProgressionPanelFigure progression={progression} scenario="untreated"/> : progressionNeeds('radiograph', 'Baseline radiograph')},
    {label: 'Estimated Periodontal Progression With Treatment', layout: 'full-width', status: progression?.projected.length ? 'simulation' : 'not-produced',
      headline: progression?.projected.length ? 'Compare assumed stabilization at 12, 24, 36 and 60 months. Optional regeneration levels are a separate hypothetical demonstration.' : 'Not assessable',
      value: 'Experimental assumed stabilization, not guaranteed treatment success or bone regeneration. Under the configured zero-loss treated rate only the current green bone-level contours are shown. Any configured nonzero treated loss uses the same geometric region computation. Physical root length is an explicitly identified assumption unless calibrated; pixel root length is not millimeters. Clinical treatment-outcome prediction remains unvalidated.',
      figure: progression ? <ProgressionPanelFigure progression={progression} scenario="treated"/> : outcomeNeeds},
    {
      label: 'Comparisons and Recommendations', status: 'withheld', headline: 'Clinical examination required',
      value: o.recommendation || 'Clinical periodontal examination and reviewer confirmation are required.',
      figure: <Figures><CompareSlider src={src} width={W} height={H} label="Radiograph comparison" overlay={layers} /></Figures>,
    },
  ];
}

/* Intraoral photograph (MGI) */

export function gingivitisFields(result: GingivitisPreviewResponse, src: string, gradcamUrl?: string, gradcamRegion?: number): ClinicalOutputField[] {
  const W = result.width, H = result.height, dets = result.detections, summary = result.summary;
  const graded = summary?.graded_detection_count ?? dets.filter(d => d.label).length;
  const withheld = summary?.uncertain_grade_count ?? dets.length - graded;
  const highest = summary?.highest_visible_mgi ?? null;
  const highestIndex = highest ? Number(highest.replace('MGI', '')) : null;
  const counts = [0, 1, 2, 3, 4].map(n => dets.filter(d => d.label === `MGI${n}`).length);
  const colorOf = (d: typeof dets[number]) => d.grade_status === 'uncertain' ? '#a7b0bd' : MGI_COLORS[d.class_id ?? d.candidate_class_id ?? 0];
  const regionLabel = (d: typeof dets[number]) => d.label
    ? d.label.replace('MGI', 'MGI ')
    : `Grade withheld${d.candidate_label ? ` (candidate ${d.candidate_label.replace('MGI', 'MGI ')})` : ''}`;
  const boxes = (labels: boolean) => dets.map(d => <g key={d.detection_id}>
    <rect x={d.bbox[0]} y={d.bbox[1]} width={d.bbox[2] - d.bbox[0]} height={d.bbox[3] - d.bbox[1]} fill="none" stroke={colorOf(d)} strokeWidth={2.5} />
    {labels && <text x={d.bbox[0] + 4} y={Math.max(14, d.bbox[1] - 5)} className="co-svg-label" fill={colorOf(d)}>R{d.detection_id}</text>}
  </g>);

  return [
    {
      label: 'Disease Status', status: 'withheld', headline: 'Not established',
      value: 'NOT ESTABLISHED — visible-image screening does not diagnose gingivitis.',
      figure: <Figures><Radiograph src={src} width={W} height={H} label="Source intraoral photograph" badge={{text: 'Not a diagnosis', tone: 'warn'}} tag="Source photograph" /></Figures>,
    },
    {
      label: 'Affected Regions', status: dets.length ? 'measured' : 'not-produced',
      headline: dets.length ? `${dets.length} region${dets.length === 1 ? '' : 's'} marked` : 'None detected',
      value: dets.length ? `${dets.length} visible gingival region(s) detected.` : 'No region detected; this does not rule out inflammation.',
      figure: <Figures legend={<><Key color="#a7b0bd" hollow>Withheld</Key>{MGI_COLORS.map((c, i) => <Key key={c} color={c} hollow>MGI {i}</Key>)}</>}>
        <Radiograph src={src} width={W} height={H} label="Detected gingival regions" tag="Marked regions">{() => boxes(true)}</Radiograph>
        {gradcamUrl && <ImageFigure src={gradcamUrl} alt="Grad-CAM for the selected region" tag={`Model attention${gradcamRegion !== undefined ? `, region ${gradcamRegion}` : ''}. Not a lesion boundary.`} />}
        <ol className="co-region-list" aria-label="Detected region MGI categories">
          {dets.map(d => <li key={d.detection_id}><b>Region {d.detection_id}:</b> {regionLabel(d)}</li>)}
        </ol>
      </Figures>,
    },
    {
      label: 'Structural Analysis Results', status: 'measured', headline: `${graded} graded · ${withheld} withheld`,
      value: `${graded} accepted visible MGI grade(s); ${withheld} grade(s) withheld for uncertainty.`,
      figure: <Figures><Bars items={[...counts.map((n, i) => ({label: `MGI ${i}`, value: dets.length ? n / dets.length : 0, text: String(n), color: MGI_COLORS[i]})),
        {label: 'Withheld', value: dets.length ? withheld / dets.length : 0, text: String(withheld), color: '#a7b0bd'}]} caption="Regions per grade" /></Figures>,
    },
    {
      label: 'Severity Level', status: highest ? 'measured' : 'not-produced',
      headline: highest ? `${highest.replace('MGI', 'MGI ')} highest` : 'Not assessable',
      value: `${highest ? `${highest} · ${summary?.highest_visible_category || 'visible category'}` : 'NOT ASSESSABLE'}. Validation recall for MGI 0 was zero, so a missing MGI 0 does not mean healthy gums.`,
      figure: <Figures><Gauge steps={MGI_STEPS.map(s => s.name)} active={highestIndex} value={highest ? highest.replace('MGI', 'MGI ') : '—'} sub="Highest accepted grade" /></Figures>,
    },
    {label: 'Estimated Progression (Untreated)', status: 'not-produced', headline: 'Not available', value: 'NOT AVAILABLE — no validated serial-image outcome evidence.', figure: progressionNeeds('photograph', 'Baseline photograph')},
    {label: 'Estimated Outcome (Treated/Controlled)', status: 'not-produced', headline: 'Not available', value: 'NOT AVAILABLE — no treatment-response model or outcome evidence.', figure: outcomeNeeds},
    {
      label: 'Comparisons and Recommendations', status: 'withheld', headline: 'Dental examination required',
      value: result.recommendation || 'Professional dental examination is required.',
      figure: <Figures>
        <CompareSlider src={src} width={W} height={H} label="Photograph comparison" overlay={() => boxes(false)} />
        {gradcamUrl && <ImageFigure src={gradcamUrl} alt="Grad-CAM for the selected gingival region" tag={`Selected-region model attention${gradcamRegion !== undefined ? `, region ${gradcamRegion}` : ''}. It explains the candidate grade only; it is not a lesion boundary or clinical comparison.`} />}
      </Figures>,
    },
  ];
}

/* Panoramic (BRAR) */

export function brarFields(result: BrarResult, src?: string): ClinicalOutputField[] {
  const p = result.prediction!;
  const W = result.input?.width ?? 768, H = result.input?.height ?? 384;
  const levelProbability = p.probabilities[`level_${p.level}`] ?? 0;
  const values = Object.values(p.probabilities);
  const sorted = [...values].sort((a, b) => b - a);
  const mixed = levelProbability < Math.max(...values) - 1e-6;
  const uncertain = mixed || (sorted.length > 1 && sorted[0] - sorted[1] < 0.15) || levelProbability < 0.5;
  const image = src
    ? <Radiograph src={src} width={W} height={H} label="Source panoramic radiograph" badge={{text: 'Whole-image estimate', tone: 'info'}} tag="Source image" />
    : <NoFigure title="Image not supplied" reason="Pass imageSrc to show the radiograph." />;
  const none = (t: string) => <NoFigure title={t} reason="One estimate for the whole image. No regions, boxes, landmarks or masks." />;

  return [
    {label: 'Disease Status', status: 'withheld', headline: 'Not established', value: 'NOT ESTABLISHED — this whole-image level does not diagnose periodontitis.', figure: <Figures>{image}</Figures>},
    {label: 'Affected Regions', status: 'not-produced', headline: 'Not localized', value: 'NOT LOCALIZED — the model does not identify individual teeth or sites.', figure: none('Nothing to mark')},
    {label: 'Structural Analysis Results', status: 'not-produced', headline: 'Not produced', value: 'NOT PRODUCED — BRAR is a whole-image ordinal estimate.', figure: none('Nothing to measure')},
    {
      label: 'Severity Level', status: uncertain ? 'withheld' : 'measured',
      headline: `Level ${p.level} of 3${uncertain ? ' · uncertain' : ''}`,
      value: `Level ${p.level} of 3${uncertain ? ' — uncertain or mixed signals' : ''}. Displayed probabilities are not calibrated chances of being correct.`,
      figure: <Figures>
        <Gauge steps={['Level 1', 'Level 2', 'Level 3']} active={p.level - 1} value={`Level ${p.level}`} sub={mixed ? 'Another level scored higher' : undefined} />
        <Bars items={Object.entries(p.probabilities).map(([k, v]) => ({label: k.replace('_', ' '), value: v, text: `${(v * 100).toFixed(0)}%`}))} caption="Model probabilities" />
      </Figures>,
    },
    {label: 'Estimated Progression (Untreated)', status: 'not-produced', headline: 'Not available', value: 'NOT AVAILABLE — no validated longitudinal outcome evidence.', figure: progressionNeeds('panoramic radiograph', 'Baseline panoramic radiograph')},
    {label: 'Estimated Outcome (Treated/Controlled)', status: 'not-produced', headline: 'Not available', value: 'NOT AVAILABLE — no treatment-response model or outcome evidence.', figure: outcomeNeeds},
    {label: 'Comparisons and Recommendations', status: 'withheld', headline: 'Clinical examination required', value: 'Clinical periodontal examination is required; no treatment recommendation is produced.', figure: <Figures>{image}</Figures>},
  ];
}

