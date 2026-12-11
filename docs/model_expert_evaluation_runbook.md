# Model expert-evaluation runbook

Use this runbook with **Expert validation studies** in the application
(`?pilot=expert-validation`). It evaluates a frozen research model against
independent expert references. It does not train, tune, diagnose, stage, grade,
or make treatment decisions.

## 1. Pre-register the study

Complete this before importing any image or viewing a model result.

| Field | Required entry |
| --- | --- |
| Study title | `Periodontal model expert evaluation v1` |
| Purpose | `development` for model selection, or `independent_final` only for a never-used holdout |
| Frozen model | `maskrcnn` for tooth masks, or `maskrcnn_perio_kpt` for masks plus landmarks |
| Model identity | Automatically captured checkpoint and preprocessing hashes |
| Reviewers | At least two qualified, independent dentists/periodontists |
| Adjudicator | A third qualified dentist/periodontist, independent of the first two reviews |
| Protocol version | A fixed identifier, for example `expert-evaluation-v1` |
| Approval reference | Ethics/protocol/departmental approval reference, if applicable |
| Primary outcomes | State the task-specific metrics below before any score is calculated |
| Reference policy | Enable **require adjudication before scoring** for the final study |

Do not import Training, Validation, development, previously viewed, or
historical Testing images into an `independent_final` study. If patient grouping
is unavailable, report patient independence as `UNVERIFIED` and do not treat
teeth or surfaces as independent patients.

## 2. Prepare and register cases

For every case, use the original de-identified radiograph. Record its anonymous
dataset/image code, true source split, provenance-audit reference, eligibility,
and a pseudonymous patient group when available. Check pixels and metadata for
identifiers before import.

For final evaluation, also document the original partition, selection criteria,
exposure history, and attestation that the image was never used for development.
The application blocks ineligible final-study imports and exact matches found in
its local exposure screen; the operator must still audit near duplicates and
external exposure.

## 3. Obtain blinded expert references

Assign the same frozen cases to both reviewers. Before model results are
released, each reviewer independently records:

- image quality, assessability, uncertainty, and a reason for any unavailable
  finding;
- tooth/root/surface correspondence where it is actually identifiable;
- visible CEJ, alveolar crest, and selected root-apex landmarks for structural
  evaluation; and
- a whole-tooth polygon only when mask-overlap evaluation is planned.

Experts must not see model overlays, predictions, each other's records, source
labels, or disagreement status while reviewing. Submissions are immutable;
corrections retain the original record and require a reason.

## 4. Submit first, then reveal model output

Each expert first completes and submits their independent diagnosis. The
submission is immutable for evaluation and the expert must not revise it after
seeing a model result. Once all assigned reviewers have submitted the case, the
researcher runs inference once through the study workspace. The system records
a frozen prediction snapshot and then releases the comparison.

The post-submission model view is an assisted comparison only. It must never
replace, correct, or silently alter the expert's independent reference.

Link each expert tooth/root to at most one model instance. Leave uncertain
correspondence unlinked; it is excluded and reported, never guessed from order
or location.

Open the comparison view only after this release. It displays expert reference
and model output separately and preserves both original expert submissions.

## 5. Resolve disagreement

The adjudicator reviews both independent submissions and the original image,
then appends a separate consensus reference with a written rationale. This is
not a majority vote and does not overwrite the initial ratings. Reconfirm
correspondence after adjudication, because a changed reference makes earlier
matches stale.

## 6. Calculate only compatible outcomes

| Model output | Expert reference | Report |
| --- | --- | --- |
| Tooth mask | Corresponding expert whole-tooth polygon | Dice and IoU; unmatched instances separately |
| CEJ, crest, apex landmarks | Visible expert landmarks on the original pixel grid | Mean landmark error; eligibility denominator |
| Landmark-derived RBL | Compatible expert CEJ/crest/selected-apex geometry | MAE, RMSE, signed bias in percentage points |
| Categorical model output, if a compatible frozen output exists | Confirmed expert category | Confusion matrix, macro-F1, per-class recall, and Cohen's kappa |
| Synthetic progression display | No real longitudinal follow-up reference | Plausibility/usability review only; `NOT_AVAILABLE` for forecasting accuracy |

Report inter-expert agreement separately from AI-versus-reference agreement.
Keep uncertain, not-assessable, excluded, unmatched, and missing-calibration
cases in the report with their reasons; do not convert them to correct negatives
or zero-valued errors.

## 7. Export and thesis wording

Export the generated Markdown/JSON report after all required adjudication and
correspondence are complete. It retains model hashes, reference versions,
denominators, exclusions, and timestamps.

Use this conclusion boundary: the system is a research, clinician-in-the-loop
tool that localizes and measures supported image structures. It does not provide
validated diagnosis, stage, grade, treatment, prognosis, or real progression
prediction unless separately supported by compatible expert and longitudinal
evidence.
