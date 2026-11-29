import {Explain} from './ResultKit';

export type Plain = {oneLine: string; sure: string; means: string[]; notMeans: string[]; questions: string[]};

const NOT_DIAGNOSTIC = ['It is not a diagnosis.', 'It does not determine what treatment is needed.', 'It cannot replace an examination by a dental professional.'];

export type PerioOverall = {overall_rbl_percent: number | null; best_guess_category: string | null; status: string; uncertainty_interval_percent?: number[]; included_surface_count: number; possible_surface_count: number};

export function plainPerio(overall: PerioOverall): Plain {
  const percent = overall.overall_rbl_percent;
  const band = overall.best_guess_category ? ['mild', 'moderate', 'advanced'].findIndex(key => overall.best_guess_category?.startsWith(key)) : -1;
  const questions = ['What do the gum-pocket measurements show?', 'What other examination findings are needed?', 'When should the next check-up be?'];
  if (percent === null) return {oneLine: 'The computer could not measure bone levels on this X-ray.', sure: 'It could not produce a usable measurement for this image, so there is no model estimate to rely on.', means: ['A dental professional needs to inspect the X-ray directly.'], notMeans: NOT_DIAGNOSTIC, questions};
  const amount = ['a small amount', 'a moderate amount', 'a larger amount'][band] ?? 'some';
  return {
    oneLine: `The computer measured ${amount} of radiographic bone loss, roughly ${percent.toFixed(0)}% of root length, across the tooth sides it could measure.${overall.status === 'acceptable' ? '' : ' It is not sure of the exact research band.'}`,
    sure: `${overall.status === 'acceptable' ? 'The computer kept its estimate within one research band.' : 'The computer did not keep its error range within one research band, so treat the number as a rough guide.'} It measured ${overall.included_surface_count} of ${overall.possible_surface_count} tooth sides.`,
    means: ['The X-ray may show loss of bone that supports the teeth.', 'A clinician needs gum and periodontal measurements to determine whether this corresponds to disease.'],
    notMeans: ['It does not mean teeth will be lost.', ...NOT_DIAGNOSTIC],
    questions,
  };
}

const MGI_WORDS = ['no visible redness or swelling', 'mild redness or swelling', 'moderate redness or swelling', 'moderate to marked redness or swelling', 'marked redness or swelling'];

export function plainGingivitis({regionCount, top, graded, withheld}: {regionCount: number; top: string | null; graded: number; withheld: number}): Plain {
  const grade = top ? Number(top.replace('MGI', '')) : null;
  const notMeans = ['A photo cannot show bone loss or deep pockets.', 'Finding nothing does not mean the gums are healthy.', ...NOT_DIAGNOSTIC];
  const questions = ['What does the clinical gum examination show?', 'Are probing or bleeding measurements needed?', 'When should the next check-up be?'];
  if (!regionCount) return {oneLine: 'The computer found no gum areas to assess in this photo.', sure: 'It found nothing it could assess, so this tool gives no information about gum health for this image. A clearer photo in even light may work better.', means: ['A dental professional can inspect the gums directly.'], notMeans, questions};
  return {
    oneLine: grade === null ? 'The computer found gum areas but was not sure how inflamed they looked.' : `The computer saw ${MGI_WORDS[grade]} in the gum areas it could rate.`,
    sure: withheld ? `The computer rated ${graded} of ${regionCount} areas. It withheld ${withheld} ${withheld === 1 ? 'area' : 'areas'} instead of guessing.` : 'The computer was confident enough to rate every outlined area, but it can still be wrong.',
    means: ['Redness and swelling can be visible features of gum inflammation.', 'A clinician checks bleeding, plaque, pockets, and attachment in person; a photo cannot provide those findings.'],
    notMeans,
    questions,
  };
}

export function plainBrar({level, unsure}: {level: number; unsure: boolean}): Plain {
  return {
    oneLine: `The computer placed the whole X-ray at research Level ${level} of 3, where Level 1 is the lowest.${unsure ? ' The result was uncertain.' : ''}`,
    sure: unsure ? 'Another level was similarly or more probable, so treat this level as a rough guide only.' : 'The computer favoured this level over the other two, but it can still be wrong.',
    means: ['It is a general rating of the whole panoramic image.', 'A clinician can inspect the image in detail, tooth by tooth.'],
    notMeans: ['It does not show which teeth are affected.', ...NOT_DIAGNOSTIC],
    questions: ['What does this X-ray show on clinical review?', 'Are further measurements or examinations needed?', 'When should the next check-up be?'],
  };
}

const List = ({items}: {items: string[]}) => <ul>{items.map(item => <li key={item}>{item}</li>)}</ul>;
const VERIFY = {
  periapical: ['Check whether the CEJ, bone-level, and root landmarks align with the tooth anatomy.', 'Treat uncertain surfaces as not reliably measured.', 'The model does not predict root class; its measurement range reflects that limitation.'],
  gingivitis: ['Check that each model box is on gingival tissue.', 'Treat withheld grades as ungraded.', 'A missing MGI 0 is not evidence of healthy gums because connected validation recall for MGI 0 was zero.'],
  panoramic: ['The level is image-level only and has no per-tooth information.', 'If the result says mixed signals, the selected level is not the most probable displayed level.', 'The recorded holdout had a second exposure and patient grouping was not verified.'],
};
const CONFIRM = {
  periapical: ['Probing depth and clinical attachment loss at relevant sites', 'Bleeding on probing and plaque findings', 'Tooth mobility, furcation involvement, history, and relevant clinical context'],
  gingivitis: ['Bleeding on probing and plaque findings', 'Probing depth and attachment-level assessment when clinically indicated'],
  panoramic: ['Clinical and radiographic review at the tooth and site level', 'Any measurements required by the local clinical protocol'],
};

export function Understanding({kind, plain}: {kind: 'periapical' | 'gingivitis' | 'panoramic'; plain: Plain}) {
  return <section className="rk-understand" aria-label="Understanding this result">
    <span className="eyebrow">UNDERSTANDING THIS RESULT</span>
    <Explain title="How sure is the computer?"><p>{plain.sure}</p></Explain>
    <div className="rk-two"><Explain title="What this may mean"><List items={plain.means} /></Explain><Explain kind="warn" title="What this does not mean"><List items={plain.notMeans} /></Explain></div>
    <Explain title="Questions to ask at a dental appointment"><List items={plain.questions} /></Explain>
    <details className="rk-details"><summary>For clinician review: verify and confirm independently</summary><Explain title="Verify on the image"><List items={VERIFY[kind]} /></Explain><Explain title="Confirm clinically"><List items={CONFIRM[kind]} /></Explain></details>
  </section>;
}
