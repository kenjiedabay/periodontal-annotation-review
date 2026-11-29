# Expert validation studies

Open **Expert validation studies** in the application navigation, or
`http://127.0.0.1:5173/?pilot=expert-validation`.

This is a research workflow, not a clinically validated diagnostic or treatment
system. No training is performed. Original DenPAR/Perio-KPT files, splits,
checkpoints and previous blind-first records are not rewritten.

## Inspected foundation and implementation plan

The existing application already had:

- `review_foundation.py`: source provenance, append-only JSON, original-pixel
  geometry, independent annotations, reveal gates and Mask R-CNN snapshots.
- `ReviewFoundationPanel` / `UnifiedExpertWorkflow`: individual image review.
- `expert_correction.py`: a separate assisted Training correction batch.
- `dataset_validation.py`: source quality/eligibility review.
- `tooth_segmentation.py`: frozen epoch-8 Mask R-CNN ResNet-50 FPN inference.
- `perio_kpt_connected_inference.py`: actual connected landmark inference and
  experimental RBL estimates, with unknown root class and no predicted FDI.

The study workspace adds authenticated study assignments, multi-expert blind
review, adjudication, frozen model comparisons and eligible evaluation/export.
It reuses the append-only writer, preprocessing, Mask R-CNN and Perio-KPT
pipelines, and the existing geometric RBL definition. It does not migrate old
review records into new studies or treat assisted corrections as independent
references. No database or dependency was added.

The main compatibility risks were shared API/UI entrypoints and alternate
inference routes. Changes to entrypoints are additive. A pixel-matching gate
prevents registered study images from bypassing the study workflow through
legacy inference endpoints. Other images retain their existing behavior.

## Local expert-name selection

Experts do not enter access codes, usernames, or passwords. Open Expert Dataset
Validation, enter a name, and open the validation queue. The first entry creates a
stable self-reported local reviewer identity; entering the same normalized name
resumes its records. No prior name provisioning is required.

```powershell
.venv/Scripts/python.exe provision_expert_validation.py --local --code expert-01 --display-name "Dr. Actual Name" --role reviewer --qualified --qualification "Dentist"
```

Researchers may optionally provision qualification-verified names with the command
above. Use actual verified qualifications only. The same `--local` option supports an
adjudicator. Role checks, study assignments, independent-review gates and version
history remain enforced. Name entry trusts the person at the workstation:
it records the selected identity but does not authenticate who selected it. The
researcher must supervise name switching during independent review.

Expert-name entry and resolution require a loopback connection and, when
present, a localhost browser Origin. Existing bearer-token access remains compatible
for provisioned integrations. Bind the backend to 127.0.0.1 for this workflow.

## Operator setup (legacy token provisioning remains supported)

Run from the `backend` directory using the existing virtual environment:

```powershell
.venv/Scripts/python.exe provision_expert_validation.py --code researcher-01 --role researcher
.venv/Scripts/python.exe provision_expert_validation.py --code expert-01 --display-name "Dr. Actual Name 1" --role reviewer --qualified --qualification "Dentist"
.venv/Scripts/python.exe provision_expert_validation.py --code expert-02 --display-name "Dr. Actual Name 2" --role reviewer --qualified --qualification "Periodontist"
.venv/Scripts/python.exe provision_expert_validation.py --code panel-01 --role adjudicator --qualified --qualification "Periodontist"
.venv/Scripts/python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Then, from `frontend`, run `npm.cmd run dev -- --host 127.0.0.1`.
Use the port Vite prints. `VITE_API_URL` can select another API origin.

The operator must verify professional qualification, authorization and consent
before setting `--qualified`. Qualification text is optional; do not enter a
professional's personal identifier unless specifically authorized and necessary.
Each command prints a random access token once. Share it privately with its
assigned user. Only SHA-256 hashes are saved in
`datasets/review/expert_validation_credentials.json`. The script refuses to
overwrite an existing account. Researchers and blinded experts use separate
accounts. An expert can also have the adjudicator role, when authorized.

No real accounts, qualification attestations, studies or expert annotations are
created by implementation or tests. Operators must perform this setup themselves.

This is a local-file prototype. Keep it on a controlled workstation/network.
The new endpoints authenticate bearer tokens; legacy endpoints are not converted
into an authenticated multi-tenant application. For remote use, deployment access
control, HTTPS, credential revocation procedures, backups and institutional
privacy/ethics approval remain operator responsibilities. Do not expose the
legacy API publicly as if it had the new study access controls.

## Workflow

1. **Create a study as a researcher.** Select development or independent final
   evaluation; assign at least one qualified reviewer and optional adjudicators.
   Supply the expert-approved protocol, version, approval reference, optional
   severity categories/definitions, and the primary reference reviewer. No
   default clinical staging thresholds are supplied. Freeze Mask R-CNN alone or
   Mask R-CNN plus Perio-KPT. The server records actual checkpoint hashes and
   preprocessing configuration. Missing required checkpoints block creation.
2. **Register original de-identified PNG/JPEG radiographs.** Supply anonymous
   dataset/image codes, the real split, an optional pseudonymous patient group,
   eligibility and a provenance-audit reference. The operator checks burned-in
   identifiers and metadata before importing. The server generates a random
   case ID, strips container metadata by lossless PNG re-encoding, records source,
   stored-file and grayscale-pixel hashes, and rejects duplicate images/source
   IDs. Original files are untouched. Only 8-bit grayscale/RGB PNG/JPEG up to
   25 megapixels and 30 MB are accepted; DICOM and 16-bit images need a separately
   documented conversion before import.
3. **Review independently.** Experts see the original radiograph and only their
   own drafts/history. Record image quality, assessability, uncertainty, comments,
   identifiable FDI, tooth type, root information and distinct mesial/distal
   findings. Add anatomical roots, place their visible apices, and explicitly
   select the appropriate root for each surface. Place CEJ/crest only where
   visible. Do not substitute restorations or crown margins for CEJ. Uncertain,
   missing and inapplicable landmarks carry reasons and no coordinates. Optional
   tooth-mask polygons support subsequent mask overlap scoring.
4. **Save or submit.** Every draft/submission is a new record. Submissions are
   immutable. Before comparison release, a correction requires the latest parent
   record ID and a reason; the original submission remains intact. Drafts do not
   unlock comparison. All assigned reviewers must have a submission.
5. **Release and run inference.** After all submissions, a researcher can run the
   actual frozen pipeline once for an eligible case. Failures do not create
   placeholder predictions. New service instances prevent stale cached weights;
   checkpoint hashes are checked before and after inference. The optional
   connected pipeline receives the same detector instance without changing
   weights or architecture. Recorded output is an immutable snapshot. Opening
   comparison, generating a report with a completed case or exporting releases
   that case and prevents subsequent blind-record edits. Later corrections use
   the separate adjudication workflow.
6. **Compare and document correspondence.** Side-by-side original-image overlays
   show the reference and model separately. FDI is not a model output. A researcher
   or assigned adjudicator explicitly links each reference tooth to at most one
   model instance and maps anatomical roots to supported model root landmarks.
   Matching is versioned and bound to exact prediction/reference IDs. Unknown
   correspondence stays excluded; it is never guessed from list order.
7. **Record disagreements and adjudicate.** Differences in paired expert ratings
   are listed automatically. Manual discrepancies include case/tooth/surface,
   component, category, notes, and the actual comparison/reference snapshot.
   An authorized adjudicator cites every current independent submission and
   appends a reference with a rationale. No majority vote occurs. Uncertain and
   unassessable references remain valid. A changed reference invalidates old
   correspondence for scoring until it is explicitly reconfirmed. Only an
   assigned adjudicator can resolve a discrepancy by linking an adjudication.
8. **Report/export.** Researchers calculate eligible results and download a ZIP
   of JSON tables and a readable Markdown report. Unfinished cross-review records
   cannot be exported. Optional usefulness questionnaires are stored separately;
   the latest response per expert contributes to the descriptive questionnaire
   summary, while all response versions remain in the export.

Eligibility changes and optional calibration use separate append-only records.
Changing eligibility cannot change source split or override final-study exposure
gates. Calibration needs horizontal/vertical mm-per-original-pixel spacing, a
source reference, a qualified verifier, and a reason. Display DPI is not a valid
calibration source.

## Final-evaluation gates and independence

Historical `Testing` can enter only the explicit
`historical_image_expert_reference_review` purpose, with original partition,
selection criteria and exposure history retained. It remains prohibited for
development and independent-final studies. See [the controlled historical pilot](historical_expert_pilot.md)
for its manifest, launch procedure and mandatory-adjudication protocol option.
Existing studies default to their original primary-reviewer reference policy;
the opt-in option blocks model scoring until all eligible cases are adjudicated
and recorded discrepancies resolved. `Training`,
`Validation` and other development cases can enter development studies only.
Independent final studies accept only `independent_holdout`, an explicit
never-used-for-development attestation, and a completed local exposure screen.

The screen reads available DenPAR images, project raw images and extracted
Perio-KPT images, excluding mask folders, and treats exact grayscale matches to
any of them as exposed. A missing source root or unreadable image fails closed
for final-study import. It caches by source path/size/mtime and is not a
near-duplicate detector. Recompressed, transformed or externally exposed images
still require a human provenance audit. Cross-study duplicate images are
rejected. Known anonymous patient-group overlap with registered development or
historical cases excludes final evaluation, including overlap recorded after
initial import. The report rechecks source integrity and these gates.

**Patient independence remains UNVERIFIED**, even when all supplied group IDs
differ. The application cannot prove that missing/incorrect IDs, unregistered
patients or externally exposed images are independent. Multiple tooth surfaces
are never counted as independent patients. A study with one expert works, but
cannot estimate inter-expert reliability.

## Metrics and their prerequisites

All runtime observations come from eligible, completed records. Missing results
are JSON `null` / `NOT AVAILABLE`, not fabricated zeros. Case-level and
metric-specific denominators/exclusions are exported. Reports identify the
reference versions, model hashes, evaluation configuration and timestamp.

| Metric | Required data and behavior |
| --- | --- |
| Confusion matrix, accuracy, precision, sensitivity/recall, specificity, F1 | Compatible paired categorical observations; binary positive class is explicitly `present`, and arbitrary approved multiclass sets are supported by the metric implementation. Uncertain/unassessable labels are excluded and counted. Per-class denominators are supplied. |
| Cohen's kappa | Two categorical raters paired by confirmed FDI and surface. Inter-expert results are separate from AI/expert results. Constant ratings or no pairs return undefined. |
| Fleiss' kappa | At least three raters with complete, balanced categorical panels. Missing/uncertain ratings are not imputed. |
| MAE, RMSE, signed bias | Compatible RBL geometry: `100 * distance(CEJ, crest) / distance(CEJ, selected root apex)`. Both sides use the existing geometric validity gates; unit is percentage points. |
| Mean Euclidean landmark error | Visible reference landmark, model confidence at least 0.45, confirmed tooth/root correspondence, original-image pixels. |
| Calibrated distance error | The above plus separately recorded expert-verified image calibration. Anisotropic x/y spacing is respected. Calibrated denominators are separate. |
| Dice and IoU | A blind whole-tooth reference polygon rasterized on the original image grid and an explicitly corresponding frozen model mask. These are matched-mask scores, not detection AP or lesion segmentation. Unmatched model instances are counted separately. |
| Confidence intervals | Reproducible 95% percentile patient-cluster bootstrap for mean absolute RBL error, pixel landmark error and Dice, when at least two known patient groups exist. No tooth-independent CI is invented. Kappa CIs are not implemented. |
| Progression accuracy | NOT AVAILABLE: no frozen progression model and verified subsequent examinations in this schema. Simulation plausibility cannot count as predictive accuracy. |

The available frozen models do **not** predict clinical periodontal diagnosis,
FDI identity, clinical staging, horizontal/angular classification, or validated
progression. Thus AI-versus-expert categorical metrics remain unavailable for
these targets; generic metric code is tested but does not manufacture model
labels. Experimental direct RBL regression/category outputs are shown separately
and are not scored against a possibly incompatible expert severity protocol.
Only compatible landmark-derived RBL is scored in this implementation.

The project environment has NumPy but not scikit-learn, SciPy or statsmodels.
Small metric definitions use NumPy and are tested on hand-checkable synthetic
fixtures; no extra dependency was installed. Bootstrap intervals are conditional
on correct supplied grouping, not proof of patient independence or population
generalization.

## API and schema

All routes below use `Authorization: Bearer <provisioned-token>` and prefix
`/api/expert-validation`. Requests reject unknown fields and non-finite numbers.
The schema is version 1; a study protocol/model configuration is immutable at
study version 1. Amendments to the study design require a new study; existing
cases are not silently moved or duplicated between studies.

| Route | Role / purpose |
| --- | --- |
| `GET /session` | Current authorized pseudonymous account |
| `GET /accounts` | Researcher; configured profiles, never credential hashes |
| `GET, POST /studies` | List assigned studies; researcher creates frozen study |
| `GET, POST /studies/{study}/cases` | Assigned access; researcher imports original image plus JSON metadata in multipart form |
| `GET /studies/{study}/cases/{case}/image` | Assigned access; original-pixel PNG, no-store |
| `POST .../reviews` | Assigned reviewer; draft/submission, parent, reason, assessment |
| `POST .../eligibility` | Researcher; versioned eligibility disposition |
| `POST .../calibration` | Researcher; documented expert-verified physical calibration |
| `POST .../predictions` | Researcher, all blind submissions complete, eligible case; freeze actual output once |
| `GET .../comparison` | All assigned submissions complete; releases assessments and available frozen prediction |
| `POST .../matching` | Researcher/assigned adjudicator; explicit version-bound correspondence |
| `POST .../adjudications` | Assigned adjudicator; separate reference with all submission IDs and rationale |
| `POST .../discrepancies` | Released-case participants; versioned observations; adjudicator resolves |
| `POST /studies/{study}/questionnaires` | Assigned experts; items 1–9 as integers 1–5 or null; optional feedback |
| `GET /studies/{study}/report` | Researcher; eligible metrics and denominators |
| `GET /studies/{study}/export` | Researcher; structured records and readable report ZIP |

`Assessment` contains image quality/assessability, uncertainty, comments,
CEJ-rule confirmation and teeth. A tooth has a stable local key, nullable FDI,
type, root information, named anatomical roots, distinct surfaces and an optional
mask polygon. Each surface stores finding, pattern, protocol severity, CEJ,
crest, selected root ID, uncertainty and notes. A landmark stores visibility,
an optional original-pixel point and a reason. Non-visible coordinates are
rejected, as are duplicated FDI/surface/root identities and invalid root links.

Every event has a UUID record ID, schema/study version, anonymous case ID when
applicable, UTC timestamp and pseudonymous creator. Optimistic parent-ID checks
reject stale edits. Prediction records include actual output, checkpoint hashes,
model/configuration versions, thresholds and input pixel hash. Correspondence
records bind exact reference and prediction versions. Discrepancy snapshots keep
the values available when the discrepancy was recorded.

## Persistence, privacy and limitations

Records live under `datasets/review/expert_validation_v1/study-*/`:
`study.json`, metadata-free `images/case-*.png`, and append-only `events/*.json`.
They are separate from existing stores and ignored by Git. Complete event files
are published with an exclusive hard-link operation; an existing record cannot
be overwritten. An exclusive process lock plus thread lock serializes mutations
across workers. After an abnormal crash, an operator must confirm no writer is
running before removing the stale `.write.lock`. A crash between image import
and its event can leave an orphan image; it is not silently counted as a case.
The store is not a transactional database, tamper-proof ledger, encrypted archive
or large-scale multi-user service. Filesystem users with write access can alter
files; controlled permissions and backups are required.

No patient names, addresses, contact fields, source filenames, absolute source
paths, account tokens or credential hashes are exported. Free text rejects email
addresses and absolute local/network paths. This is not a complete automated PHI
detector: operators and experts must use anonymous codes and review narrative
text/burned-in image content. Numeric patient identifiers or names embedded in
otherwise allowed text cannot be reliably identified automatically. Images are
not bundled in the research export.

The ZIP contains the effective manifest; all expert annotation versions; frozen
predictions; adjudications; discrepancy snapshots; automatic expert disagreements;
matching, eligibility and calibration histories; separate questionnaire records;
evaluation metrics; exclusions/uncertainty; metadata; and `report.md`. JSON avoids
CSV formula execution hazards. No output is labeled an actual thesis result
unless eligible real records exist.

Remaining limits: no multi-center account service, no automated credential
verification, no near-duplicate recognition, no complete patient linkage,
no automatic adjudication, no model-predicted FDI, no longitudinal-ground-truth
import/evaluation, no clinical treatment generator, no diagnostic categorical
model promotion, and no Kappa confidence intervals. Final report selection uses
the predeclared primary reviewer unless an adjudicated reference exists; it does
not silently average conflicting experts. Unknown FDI cannot be paired for
categorical inter-expert agreement.

## Changed files

- `backend/app/expert_validation*.py`: schemas, access/persistence, endpoints,
  metrics and report construction.
- `backend/provision_expert_validation.py`: local operator account provisioning.
- `backend/main.py`: additive router registration.
- `backend/app/review_foundation.py`: protect registered study images from
  alternate legacy inference routes, without rewriting legacy records.
- `backend/app/perio_kpt_connected_inference.py`: optional detector injection;
  existing calls and model architecture/checkpoints remain unchanged.
- `frontend/src/features/expert-validation/ExpertStudy*.tsx`, feature CSS, and
  `frontend/src/features/expert-validation/expertValidation.ts`: study setup, blind editor, case controls,
  comparison/adjudication, questionnaire and reports.
- `frontend/src/AnnotationApp.tsx`: additive navigation/query entrypoint.
- `backend/test_expert_validation.py`, `test_expert_validation_browser.py`:
  isolated synthetic fixtures; no real expert annotations or study results.
- `backend/test_review_foundation_browser.py`: update stale selectors to the
  already-existing review cards and case library. Synthetic library fixtures
  preserve the original blind/reveal/version/approval/failure assertions without
  restoring the removed dropdown/upload navigation or touching real data.

## Verification

Commands and executed outcomes are recorded in
`docs/expert_validation_verification.md`. Tests use isolated temporary stores and
synthetic observations. They are software verification, not clinical validation.
