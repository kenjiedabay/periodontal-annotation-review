import type { Assessment, Landmark, Surface, Tooth } from './expertValidation';

/**
 * Pure rules for the simplified expert-validation workflow.
 * Nothing in here touches React or the network, so it is easy to unit test.
 */

export type Category = 'denpar' | 'perio_kpt' | 'brar' | 'gingivitis_mgi';
export type SlotKind = 'cej' | 'crest' | 'apex';
export type Slot = { id: string; label: string; kind: SlotKind; tooth: number; side?: number; root?: number; mark: Landmark };

export const CATEGORY_NAMES: Record<Category, string> = { denpar: 'DenPAR', perio_kpt: 'Perio-KPT', brar: 'BRAR', gingivitis_mgi: 'Intraoral / MGI' };
export const isCategory = (value: string): value is Category => value in CATEGORY_NAMES;
export const isToothCategory = (category: Category) => category !== 'gingivitis_mgi';

const PLACEHOLDER = 'Not yet assessed';
export const FDI = /^[1-4][1-8]$/;
export const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const hasReason = (reasons: string[]) => reasons.some(x => x.trim() && x.trim() !== PLACEHOLDER);

/** A landmark is "decided" once it is placed on the image or explicitly marked not visible. */
export const decided = (m: Landmark) =>
  (m.state === 'visible' && m.point !== null) || (m.state !== 'visible' && m.reason.trim() !== '' && m.reason.trim() !== PLACEHOLDER);

/** A surface the expert has not answered yet still carries the blank-tooth placeholder. */
export const isUnanswered = (s: Surface) =>
  s.finding === 'indeterminate' && s.uncertainty_reasons.length > 0 && s.uncertainty_reasons.every(x => x.trim() === PLACEHOLDER);

/** Landmarks the expert must decide for one tooth. Only surfaces with evident bone loss need points. */
export function toothSlots(tooth: Tooth, ti: number): Slot[] {
  const evident = tooth.surfaces.map((s, si) => ({ s, si })).filter(x => x.s.finding === 'present');
  if (!evident.length) return [];
  const out: Slot[] = [];
  for (const { s, si } of evident) {
    out.push({ id: `${ti}-${si}-cej`, label: `${cap(s.surface)} CEJ`, kind: 'cej', tooth: ti, side: si, mark: s.cej });
    out.push({ id: `${ti}-${si}-crest`, label: `${cap(s.surface)} bone crest`, kind: 'crest', tooth: ti, side: si, mark: s.crest });
  }
  tooth.roots.forEach((r, ri) => out.push({ id: `${ti}-r${ri}`, label: tooth.roots.length > 1 ? `Root ${ri + 1} apex` : 'Root apex', kind: 'apex', tooth: ti, root: ri, mark: r.apex }));
  return out;
}

export function markOf(d: Assessment, s: Slot): Landmark {
  const t = d.teeth[s.tooth];
  return s.kind === 'apex' ? t.roots[s.root!].apex : t.surfaces[s.side!][s.kind];
}

export const brarLevel = (value: number): '1' | '2' | '3' => (value < 0.25 ? '1' : value <= 1 ? '2' : '3');

export function requiredKeys(category: Category, assessability: string): string[] {
  if (assessability === 'not_assessable') return category === 'denpar' ? ['segmentation_suitability'] : [];
  switch (category) {
    case 'perio_kpt': return ['tooth_identity', 'cej_landmark', 'crest_landmark', 'root_apex', 'surface_assessability', 'rbl_measurement', 'landmark_usability'];
    case 'denpar': return ['tooth_identity', 'tooth_boundary', 'tooth_visibility', 'adjacent_separation', 'segmentation_suitability'];
    case 'brar': return ['maximum_loss_fdi', 'maximum_loss_surface', 'bone_loss_percent', 'reviewer_brar', 'reviewer_level'];
    default: return ['highest_visible_mgi', 'inflammation_distribution', 'assessment_confidence'];
  }
}

const QUESTION_LABEL: Record<string, string> = {
  tooth_visibility: 'How much of the tooth is visible', adjacent_separation: 'Whether adjacent teeth are separated correctly',
  segmentation_suitability: 'Segmentation suitability', maximum_loss_fdi: 'The site with maximum bone loss', maximum_loss_surface: 'The site with maximum bone loss',
  bone_loss_percent: 'Bone-loss percentage', reviewer_brar: 'BRAR value', reviewer_level: 'BRAR level',
  highest_visible_mgi: 'Highest visible MGI category', inflammation_distribution: 'Distribution of inflammation', assessment_confidence: 'Your confidence',
};

const summarize = (marks: Landmark[]) =>
  !marks.length ? 'not_visible'
    : marks.every(m => m.state === 'visible' && m.point) ? 'correct'
      : marks.every(m => m.state === 'not_visible') ? 'not_visible' : 'uncertain';

/**
 * The previous workflow asked 7–8 checklist questions that restate what the expert already did on the image.
 * Those answers are now derived from the markings, and only questions that cannot be inferred are asked.
 * The values come from the same option sets the backend already accepts.
 */
export function deriveAnswers(a: Assessment, category: Category, age?: number | null): Record<string, string> {
  const out = { ...a.quiz_answers };
  if (category === 'gingivitis_mgi' || a.assessability === 'not_assessable') return out;
  if (category === 'brar') {
    const loss = Number(out.bone_loss_percent);
    if (out.bone_loss_percent && age && Number.isFinite(loss)) { const v = loss / age; out.reviewer_brar = v.toFixed(3); out.reviewer_level = brarLevel(v); }
    else { delete out.reviewer_brar; delete out.reviewer_level; }
    return out;
  }
  out.tooth_identity = a.teeth.length && a.teeth.every(t => FDI.test(t.fdi || '')) ? 'correct' : 'unable';
  if (category === 'denpar') { out.tooth_boundary = a.teeth.length && a.teeth.every(t => t.mask_polygon.length >= 3) ? 'correct' : 'not_assessable'; return out; }
  const slots = a.teeth.flatMap((t, i) => toothSlots(t, i));
  const marks = (kind: SlotKind) => slots.filter(s => s.kind === kind).map(s => s.mark);
  out.cej_landmark = summarize(marks('cej')); out.crest_landmark = summarize(marks('crest')); out.root_apex = summarize(marks('apex'));
  const usable = (side: string) => a.teeth.some(t => t.surfaces.some(s => s.surface === side && s.finding !== 'indeterminate' && s.finding !== 'not_assessable'));
  out.surface_assessability = usable('mesial') && usable('distal') ? 'both' : usable('mesial') ? 'mesial_only' : usable('distal') ? 'distal_only' : 'neither';
  const complete = slots.length > 0 && slots.every(s => s.mark.state === 'visible' && s.mark.point);
  out.rbl_measurement = complete ? 'correct' : 'not_measurable';
  out.landmark_usability = complete ? 'yes' : 'no';
  return out;
}

/** Everything still blocking submission, in plain language. Empty means the review can be submitted. */
export function submissionIssues(a: Assessment, category: Category, ctx: { imageReady: boolean; age?: number | null }): string[] {
  if (!ctx.imageReady) return ['Wait for the image to finish loading.'];
  const out: string[] = [];
  if (a.assessability !== 'assessable' && !hasReason(a.uncertainty_reasons)) out.push('Say briefly why the image is limited or not assessable.');
  const answers = deriveAnswers(a, category, ctx.age);
  if (a.assessability === 'not_assessable') {
    if (category === 'denpar' && !answers.segmentation_suitability) out.push('Choose the segmentation suitability.');
    return out;
  }
  if (category !== 'gingivitis_mgi') {
    if (!a.cej_rule_confirmed) out.push('Confirm that restoration or crown margins were not used as the CEJ.');
    if (!a.teeth.length) out.push('Add at least one tooth, or mark the image not assessable.');
    a.teeth.forEach((t, i) => {
      const name = `Tooth ${t.fdi || i + 1}`;
      if (t.fdi && !FDI.test(t.fdi)) out.push(`${name}: enter a valid two-digit FDI number or leave it blank when identity is unknown.`);
      t.surfaces.forEach(s => {
        if (isUnanswered(s)) out.push(`${name}: choose a finding for the ${s.surface} side.`);
        else if (s.finding === 'indeterminate' && !hasReason(s.uncertainty_reasons)) out.push(`${name}: say why the ${s.surface} side can’t be assessed.`);
      });
      toothSlots(t, i).forEach(slot => { if (!decided(slot.mark)) out.push(`${name}: place or skip “${slot.label}”.`); });
    });
  }
  if (category === 'brar' && !ctx.age) out.push('This case has no recorded age, so BRAR can’t be calculated. Ask the researcher to check it.');
  const missing = [...new Set(requiredKeys(category, a.assessability).filter(k => !answers[k]).map(k => QUESTION_LABEL[k] || k))];
  missing.forEach(label => out.push(`Answer: ${label}.`));
  return out;
}

/** Clean the draft for the server. Submitted reviews also get derived answers and tidy, non-placeholder reasons. */
export function prepareForSave(a: Assessment, category: Category, age: number | null | undefined, decision: 'draft' | 'submitted'): Assessment {
  const out = structuredClone(a);
  out.uncertainty_reasons = out.uncertainty_reasons.filter(x => x.trim());
  out.teeth.forEach(t => t.surfaces.forEach(s => { s.uncertainty_reasons = s.uncertainty_reasons.filter(x => x.trim()); }));
  if (decision === 'draft') return out;
  out.uncertainty_reasons = out.uncertainty_reasons.filter(x => x.trim() !== PLACEHOLDER);
  if (out.assessability === 'not_assessable') out.teeth = [];
  out.quiz_answers = deriveAnswers(out, category, age);
  const skipped = (): Landmark => ({ state: 'not_applicable', point: null, reason: 'Not required for this finding' });
  out.teeth.forEach((t, ti) => {
    const needed = new Set(toothSlots(t, ti).map(s => s.id));
    t.surfaces.forEach((s, si) => {
      s.uncertainty_reasons = s.uncertainty_reasons.filter(x => x.trim() !== PLACEHOLDER);
      if (!needed.has(`${ti}-${si}-cej`)) s.cej = skipped();
      if (!needed.has(`${ti}-${si}-crest`)) s.crest = skipped();
    });
    t.roots.forEach((r, ri) => { if (!needed.has(`${ti}-r${ri}`)) r.apex = skipped(); });
  });
  return out;
}
