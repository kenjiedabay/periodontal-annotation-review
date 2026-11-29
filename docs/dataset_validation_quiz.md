# Dataset-based expert validation quiz


Implemented 2026-10-28. Entry: `?pilot=expert-validation` (also the default application page).

## Reviewer flow

Enter an expert name, choose an available dataset category, and review one image at a time. The first use creates a stable self-reported local reviewer identity and later use of the same normalized name resumes it; no prior name provisioning is required. Save progress or submit and continue. A successful POST response supplies the accepted immutable version before progress changes or the next incomplete image opens. Failed requests retain the current annotations. Navigation alone never submits a review. Reopening retains version history and revision-reason requirements; released records are locked by the backend and displayed as locked.

Categories use authorized case API responses, grouped separately by study and normalized dataset category. Counts are personal submissions, not totals across reviewers. The backend already prohibits duplicate image pixels at import. No categories, counts, studies, approvals, or experts are fabricated. Unknown dataset mappings route to the existing study workspace, not an assumed supported quiz.

Completion displays assigned unique images, submitted and remaining reviews, and submitted images with uncertainty/unassessability. It does not imply model evaluation or adjudication completion. Study details retain historical purpose, exposure notice and UNVERIFIED patient independence. Study creation and administrative tools are not shown or required in the local expert flow.

## Local assignment and image loading

The local route assigns a frozen 60-image package: the `historical-expert-pilot-v1` radiographic core (18 Perio-KPT and 12 DenPAR images), 15 cases from the blinded `brar-review-pilot-v1` package (five seeded-random cases per private published level; seed `20261104`), and 15 intraoral photographs from the frozen gingivitis Test split. MGI selection includes up to four photographs whose *highest* visible source grade is each MGI category, not merely photographs containing that grade. The frozen Test split has no highest-MGI0 image and only three highest-MGI1 images, so its allocation is 0/3/4/4/4 for MGI0-4; no image from another grade or split fills the shortfall. The expert receives the image, anonymous case ID, and age needed for BRAR calculation; published measurements and levels remain private. It does not scan an arbitrary directory or create a new split. Before serving an image, the backend confines the resolved path to the project and verifies its SHA-256 hash against the frozen assignment manifest. A missing or changed source is reported as an error instead of silently substituting another image.

Each normalized expert name receives a stable internal session and an isolated append-only review history under `datasets/review/local_expert_quiz_v1/`. Returning with the same name resumes that history. The typed name is self-reported and is not evidence of identity or professional qualification.

The local quiz collects blinded expert observations and corrections. It does not reveal model predictions, calculate final model metrics, or perform adjudication. Those steps require a separately controlled evaluation process after independent reviews are complete.

## Navigation

Removed Individual Case Review and Dataset Management primary links and the duplicate Individual case review buttons on upload testing. Expert validation is the primary destination. Upload testing is inside secondary Tools. Existing deep routes and shared components remain for compatibility; source correction records are not imported into study references.

## Schema boundary

## Expert-created annotations and coverage audit

For supported radiographic queues, an expert may create a missing tooth annotation independently. Each submitted tooth requires FDI identity and separate mesial/distal records. Each surface records an explicit finding (`present`, `absent`, `indeterminate`, or `not_assessable`), pattern, provenance, CEJ/crest, linked root apex, and a derived RBL percentage when the required visible geometry is valid. Missing or non-visible landmarks leave RBL unavailable; they never produce a zero or negative label.

First versions are marked expert-created. When the expert reopens a saved version, the new append-only version may be marked expert-corrected or may explicitly accept the displayed saved expert annotation. The frozen local manifest does not import source labels as expert truth, so source/model acceptance is not fabricated. Original labels, model outputs, and expert records remain separate.

The queue dashboard exposes a read-only per-expert annotation audit. It reports positive, negative, indeterminate, unassessable, missing, created, corrected, RBL, BRAR, and MGI coverage counts. These are descriptive counts only. Unreviewed images have unknown tooth/surface denominators, and no count is interpreted as adequate representation or used automatically for training or evaluation.

BRAR follows its existing panoramic label-verification protocol: the expert identifies the maximum-loss FDI tooth and surface, places CEJ/crest/apex landmarks, records radiographic bone-loss percentage, verifies the age-normalized BRAR value, and selects Level 1/2/3. The case response includes age but never the private published measurements or level.

Intraoral/MGI review records the highest visible MGI0-MGI4 category, localized/generalized/indeterminate distribution, confidence, image quality, and assessability. It is an image-level expert assessment only; it does not validate the source's 12 region boxes, tooth identity, clinical diagnosis, probing findings, or periodontitis severity.

Perio-KPT uses the existing landmark editor without optional tooth-mask controls. DenPAR retains masks and the common required periodontal assessment questions. The frozen protocol schema contains narrative instructions and severity categories, not machine-readable per-dataset task lists. It is therefore unsafe to infer a segmentation-only protocol or silently omit its required fields. No source-specific clinical targets are invented. A Perio-KPT category with a segmentation-only frozen model explicitly says landmark model comparison is unavailable. A separately approved task-specific schema is needed to simplify DenPAR further.

Placeholder uncertainty text is not accepted as an actual reason by the quiz: on submission it is removed and normal backend validation requires real reasons. Drafts retain entered state. Assessment, quality and landmark validation remain authoritative on the backend.

## Changed files

- `frontend/src/AnnotationApp.tsx`: remove duplicate individual-review buttons.
- `frontend/src/components/ThesisNavigation.tsx`: primary validation and secondary Tools.
- `frontend/src/features/expert-validation/ExpertStudyWorkspace.tsx`: reviewer quiz entry and existing study-tools return path.
- `frontend/src/features/expert-validation/ExpertStudyQuiz.tsx`: assigned categories, sequential review, accepted-response progress, errors and completion.
- `frontend/src/features/expert-validation/ExpertStudyEditor.tsx`: reuse editor with dataset-aware optional mask controls.
- `frontend/src/features/expert-validation/ExpertStudyWorkspace.css`: category and progress layout.
- `frontend/src/features/expert-validation/expertValidation.ts`: additive safe category and review-lock types.
- `backend/app/expert_validation.py`: expose only normalized category and release-lock status, without source identities or labels.
- `backend/test_expert_validation_quiz.py`: category authorization, blind isolation, read-only lock metadata.
- `backend/test_expert_validation_browser.py`: sequential submission, injected failure, independent reviews, mobile layout, historical and legacy scoring behavior.
- This document and supersession notice in `docs/frontend_workflow_redesign.md`.

## Verification

- `npm.cmd run test:annotation`: 14 passed.
- `npm.cmd run build`: passed; existing bundle-size warning remains.
- Backend: 42 passed across `test_expert_validation_quiz.py`, `test_expert_validation_progress.py`, `test_expert_validation.py`, `test_historical_expert_pilot.py`, `test_expert_local_access.py`.
- Edge browser: 2 passed (historical mandatory-adjudication and ordinary study), `test_expert_validation_browser.py`. Synthetic isolated cases only. Verified rejected submission retains comments and current image, successful submission advances, actual completion, independent reviewer isolation, no implicit release, report/export behavior, removed navigation, and no horizontal overflow at 390px.
- Browser artifacts: `artifacts/pytest-tmp/dataset-quiz-browser-final/`. Mobile screenshot inspected; synthetic noise images are test fixtures, not clinical evidence. Final wording-only separator cleanup follows these screenshots.

No training, weights, source manifests, partitions, real expert records, or actual study records were changed. Assignments refresh when entering the quiz or using Refresh assignments; there is no live push of another session's updates. Backend version checks and release locks remain authoritative.
