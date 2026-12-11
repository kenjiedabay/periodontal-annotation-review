import {plainGingivitis, plainPerio} from './Plain';
import {Explain, Meter, OrdinalScale, ProbabilityBars, ResultHero, Stat, type Tone} from './ResultKit';

export const MGI_STEPS = [
  {key: 'MGI0', name: 'MGI 0', hint: 'No visible inflammation finding'},
  {key: 'MGI1', name: 'MGI 1', hint: 'Mild visible inflammatory changes'},
  {key: 'MGI2', name: 'MGI 2', hint: 'Moderate visible inflammatory changes'},
  {key: 'MGI3', name: 'MGI 3', hint: 'Marked visible inflammatory changes'},
  {key: 'MGI4', name: 'MGI 4', hint: 'Severe visible inflammatory changes'},
];
const mgiTone = (value: number | null): Tone => value === null ? 'uncertain' : value <= 1 ? 'low' : value === 2 ? 'mid' : 'high';

export function GingivitisOverview({summary, regionCount, distribution}: {
  summary?: {highest_visible_mgi?: string | null; graded_detection_count?: number; uncertain_grade_count?: number};
  regionCount: number; distribution: Record<string, number>;
}) {
  if (!regionCount) return <div className="rk-summary"><Explain kind="warn" title="No gingival region detected"><p>No area passed the detector threshold. This does <b>not</b> rule out inflammation. Retake the photo with the gums in clear, even light.</p></Explain></div>;
  const top = summary?.highest_visible_mgi ?? null;
  const numeric = top ? Number(top.replace('MGI', '')) : null;
  const withheld = summary?.uncertain_grade_count ?? 0;
  return <div className="rk-summary">
    <ResultHero eyebrow="GINGIVAL SCREENING" title="Highest accepted grade" tone={mgiTone(numeric)} value={top ? top.replace('MGI', 'MGI ') : 'None'} chip={withheld ? `${withheld} withheld` : undefined} plain={plainGingivitis({regionCount, top, graded: summary?.graded_detection_count ?? 0, withheld}).oneLine} sub={`${regionCount} region${regionCount === 1 ? '' : 's'} localized; ${summary?.graded_detection_count ?? 0} received a confident grade.${top ? '' : ' No region reached the grade-confidence threshold.'}`} />
    <OrdinalScale label="Modified Gingival Index" steps={MGI_STEPS} active={numeric} />
    {Object.keys(distribution).length > 0 && <div className="rk-stats">{Object.entries(distribution).sort().map(([key, value]) => <Stat key={key} label={key} value={`${value} region${value === 1 ? '' : 's'}`} />)}</div>}
    <Explain title="Why some grades are withheld"><p>Detection and grading are two stages. A box can be reliable while the grade inside it is not. A grade is accepted only when it reaches the configured confidence threshold; otherwise it is withheld instead of guessed.</p><p>Validation recall for MGI 0 was zero, so a missing MGI 0 does not mean the gums are healthy.</p></Explain>
  </div>;
}

export function GingivitisRegionDetail({selected}: {selected?: {label?: string | null; category?: string; region_confidence?: number; grade_confidence?: number; candidate_label?: string; grade_probabilities?: Partial<Record<string, number>>}}) {
  if (!selected) return null;
  return <div className="rk-summary">
    <Meter label="Region confidence" value={selected.region_confidence ?? 0} reading="How sure the detector is that gum tissue sits inside this box." />
    <Meter label="Grade confidence" value={selected.grade_confidence ?? 0} reading={selected.label ? `Grader probability for ${selected.label} (${selected.category}).` : `${selected.candidate_label ?? 'The candidate grade'} was below the acceptance threshold, so it was not accepted.`} />
    {selected.grade_probabilities && <ProbabilityBars items={Object.entries(selected.grade_probabilities).map(([label, value]) => ({label, value: value ?? 0}))} />}
  </div>;
}

export const RBL_BANDS = [
  {key: 'mild', name: 'Mild', hint: 'under 15%'},
  {key: 'moderate', name: 'Moderate', hint: '15–33%'},
  {key: 'advanced', name: 'Advanced', hint: 'over 33%'},
];
type Overall = {overall_rbl_percent: number | null; best_guess_category: string | null; status: string; uncertainty_interval_percent?: number[]; included_surface_count: number; possible_surface_count: number};
const bandIndex = (category?: string | null) => category ? RBL_BANDS.findIndex(band => category.startsWith(band.key)) : -1;
const bandTone = (index: number): Tone => index < 0 ? 'uncertain' : (['low', 'mid', 'high'] as const)[index];

export function PerioKptSummary({overall, toothCount, assessableTeeth}: {overall: Overall; toothCount: number; assessableTeeth: number}) {
  const percent = overall.overall_rbl_percent;
  if (percent === null) return <div className="rk-summary"><Explain kind="warn" title="No assessable bone-loss estimate"><p>{toothCount ? 'Tooth regions were found, but no surface produced a usable estimate.' : 'No tooth region passed the detector threshold.'} Try a sharper, well-centred periapical.</p></Explain></div>;
  const index = bandIndex(overall.best_guess_category), interval = overall.uncertainty_interval_percent;
  const coverage = overall.possible_surface_count ? overall.included_surface_count / overall.possible_surface_count : 0;
  return <div className="rk-summary">
    <ResultHero eyebrow="RADIOGRAPH-ONLY ESTIMATE" title="Mean radiographic bone loss" tone={bandTone(index)} value={`${percent.toFixed(0)}%`} chip={overall.status === 'acceptable' ? 'Band confirmed' : 'Band uncertain'} plain={plainPerio(overall).oneLine} sub={<>Best-guess band: <b>{index >= 0 ? RBL_BANDS[index].name.toLowerCase() : 'not assessable'}</b>{interval && <> · plausible range {interval[0].toFixed(0)}–{interval[1].toFixed(0)}%</>}.</>} />
    <OrdinalScale label="Research bone-loss bands" steps={RBL_BANDS} active={index >= 0 ? index : null} />
    <div className="rk-stats"><Stat label="Surfaces used" value={`${overall.included_surface_count}/${overall.possible_surface_count}`} /><Stat label="Teeth with estimate" value={`${assessableTeeth}/${toothCount}`} /></div>
    <Meter label="Surface coverage" value={coverage} reading="Share of detected mesial and distal surfaces that produced a measurement." />
    <Explain title="How the number is built"><p>For each tooth the model estimates bone loss as a percentage of root length on the mesial and distal surfaces. The headline is the average of usable surfaces in this image.</p><p>The bands are research cutoffs in the model code, not clinical stages.</p></Explain>
    <Explain kind="warn" title="What this does not mean"><p>It is not a full-mouth score or a Stage I–IV periodontitis diagnosis. Staging needs clinical attachment loss, probing depths, and patient history.</p></Explain>
  </div>;
}
