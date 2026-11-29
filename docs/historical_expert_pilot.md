# Controlled historical-image expert-reference pilot

This extends **Expert validation studies** (`?pilot=expert-validation`). It does
not create a second review app. Purpose:
`historical_image_expert_reference_review`.

## Restriction audit and design

Previously, import and reporting rejected `Testing` for every study. Separately,
the independent-final exact-pixel screen treats all local DenPAR/raw/Perio-KPT
images as exposed, including the protected Perio-KPT holdout. This is a
conservative source-membership screen, not proof that every holdout was trained
on. Exact duplicates across studies and source-ID duplicates have separate guards.

Only the named historical purpose permits `Testing`. Independent-final exposure,
attestation, patient-overlap and integrity checks remain intact. Historical imports
require the original partition, exposure history and selection criteria. Exposure
screen results, including incomplete screens, remain recorded and exported.
Source splits, frozen dataset manifests, checkpoints and previous reviews are not
rewritten. No training operation exists in this route. These images must not be
used for model selection/tuning or claimed as a pristine independent final test.

## Prepared allocation

`artifacts/historical-expert-pilot-v1/manifest.json` records 18 technically eligible
Perio-KPT holdout images and 12 technically eligible DenPAR historical Testing
images: 30 unique pixel hashes, 60 expected assignments, zero shortfall and zero
candidate-audit issues. All selected files match their frozen source-manifest
SHA-256 hashes. No patient identity was inferred; all patient groups are null and
patient independence remains UNVERIFIED.

The selection uses all verified holdout records and a deterministic SHA-256 rank
of DenPAR stable source IDs. It is a workload sample, not a random population
sample or a category-balanced performance study. DenPAR category/structural
coverage must be assessed by the approved protocol; no coverage is invented.
Source labels are not imported as expert truth. Known Perio-KPT source-label
quality issues do not prevent fresh expert annotation of a readable image.

Technical eligibility is not clinical assessability or privacy clearance. An
operator must inspect de-identification and protocol suitability before import.
Experts can mark images/surfaces uncertain or unassessable without fabricating
coordinates. Source partitions remain `holdout` (original directory
`holdout_test_standard_box`) and `Testing`, respectively.

## Prepare or launch

From `backend`, prepare a new audit file (existing files are never overwritten):

```powershell
.venv/Scripts/python.exe historical_expert_pilot.py prepare --manifest ../artifacts/historical-expert-pilot-v1/manifest.json
```

For a subsequent preparation choose a new manifest filename. The preparation is
read-only for source data and records missing sources, changed hashes, duplicates
and shortfalls. It does not create accounts, studies or labels.

An operator must provision real authorized accounts using
`provision_expert_validation.py`, as described in `expert_validation_workflow.md`.
Two separate qualified reviewers must be assigned to the same study. At least
one qualified adjudicator is required. Never claim qualifications or protocol
approval on someone's behalf. A local researcher-01 account is available; real expert accounts and protocol approval are still required. No real study has been launched.

Create an operator-approved JSON study config with:

- `title`: the actual study title;
- `purpose`: `historical_image_expert_reference_review`;
- `model`: `maskrcnn_perio_kpt` (available artifacts were hashed in
  `artifacts/historical-expert-pilot-v1/checkpoint-availability.json`), or
  `maskrcnn` if only tooth segmentation is being evaluated;
- `reviewers`: the two actual qualified account codes;
- `adjudicators`: authorized qualified adjudicator codes;
- `protocol`: version `historical-pilot-v1`, actual expert-approved instructions,
  `approved_by`, `approval_reference`, `reference_reviewer`, and
  `require_adjudication_before_scoring: true`.

The approved instructions must specify the target structures and tooth/surface
selection policy. Optional severity categories require expert-approved definitions.
Do not insert default clinical staging thresholds.

Start the existing backend/frontend, then run:

```powershell
.venv/Scripts/python.exe historical_expert_pilot.py launch --manifest ../artifacts/historical-expert-pilot-v1/manifest.json --study-config PATH_TO_APPROVED_CONFIG.json --privacy-and-protocol-checked
```

The launcher uses local account researcher-01 (override with --account), reaudits the manifest
before creating anything, and uses the existing authenticated API. The API
validates account qualifications and freezes actual checkpoint hashes. Both
reviewers receive all imported cases through the existing study assignments.
A separate receipt links stable pilot IDs to the API's generated case IDs and
records actual checkpoint hashes. If import fails partway, the receipt identifies
the partial study and error. Do not rerun blindly: inspect the receipt and complete
missing cases through that existing study after resolving the cause. Duplicate
guards remain active. No fake expert records are created to fill a shortfall.

## Review, adjudicate and report

1. Calibrate experts on separate development images before pilot review.
2. Experts independently save drafts and submit; source labels, model outputs and
   the other expert's records remain hidden until all assigned reviewers submit.
3. Researcher runs the frozen model once. Comparison overlays remain available for
   adjudication; numerical model scoring is blocked study-wide until every eligible
   case has complete reviews and an adjudication, with no unresolved discrepancies.
4. An authorized adjudicator cites all current independent submissions, records a
   separate reference and rationale, and resolves recorded discrepancies. Independent
   versions remain unchanged. Reconfirm tooth/root correspondence after reference
   changes; stale matches do not score.
5. Calculate the report and export the ZIP. While blocked, progress, provenance,
   exclusions and independent agreement remain available, but comparison-score rows
   are empty and quantitative model metrics unavailable. Cross-review export still
   requires completion of all started independent reviews.

The report identifies the historical workload pilot, datasets, unique images,
expected/submitted assignments, incomplete/adjudicated/unassessable cases,
unresolved discrepancies, exposure history, references and model hashes. A primary
reviewer's reference remains provisional for comparison when adjudication is
required. Older studies without this option retain their previous scoring policy.

Only compatible landmark-derived RBL, localization and matched whole-tooth masks
are scored. Cohen's kappa uses suitable independently paired categorical ratings;
it does not manufacture model disease labels. Missing metrics remain unavailable.
MGI, BRAR grading, clinical diagnosis/staging and progression are outside this pilot.
Unknown patient groups prevent patient-cluster confidence intervals; image and
surface counts are not patient counts. This is not statistically powered validation.

## Verification and changed files (2026-10-27)

- Backend API/schema/store/report: `backend/app/expert_validation.py`,
  `expert_validation_schema.py`, `expert_validation_store.py`,
  `expert_validation_report.py`.
- Manifest auditor and authenticated launcher: `backend/app/historical_expert_pilot.py`
  and `backend/historical_expert_pilot.py`.
- UI: `frontend/src/features/expert-validation/ExpertStudySetup.tsx`,
  `ExpertStudyWorkspace.tsx`, `ExpertStudyReport.tsx`, and
  `frontend/src/features/expert-validation/expertValidation.ts`.
- Tests: `backend/test_historical_expert_pilot.py` and the parameterized
  `backend/test_expert_validation_browser.py`.
- Documentation: this file and `docs/expert_validation_workflow.md`.

Actual verification:

- Final backend gate/regression run: **34 passed**, two existing deprecation warnings.
  Command: `.venv/Scripts/python.exe -m pytest test_historical_expert_pilot.py test_expert_validation.py -q -p no:cacheprovider --basetemp=../artifacts/pytest-tmp/historical-pilot-gates`.
- Earlier combined backend/browser run: **35 passed**, including both historical
  and legacy browser workflows; followed by one additional backend test and
  stronger scoring assertions in the final 34-test backend run above.
  Browser evidence: `artifacts/pytest-tmp/historical-pilot-final-approved/`.
- `npm.cmd run test:annotation`: **14 passed**.
- `npm.cmd run build`: **passed**, with the existing >500 kB bundle warning.
- Scoped tracked-file `git diff --check`: passed (line-ending notices only).
- Model identity audit: Mask R-CNN and Perio-KPT checkpoint hashes recorded;
  optional experimental direct-RBL/calibration artifacts recorded separately.
  No training, real inference evaluation or expert labels were generated.

Sandbox restrictions initially blocked Vite configuration, Playwright runtime,
and the PyTorch import used for checkpoint discovery. Approved external-sandbox
reruns completed. All automated reviews and predictions used synthetic fixtures
in isolated stores; their metrics are not pilot research results.
