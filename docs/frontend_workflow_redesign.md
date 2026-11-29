> Navigation and reviewer flow superseded by [Dataset validation quiz](dataset_validation_quiz.md). The administrative workflow below remains available.

# Guided thesis frontend — 2026-10-28

## Inspection and route map

The prior main screen exposed only study evaluation and upload testing. The
individual-review code still existed, while the correction/inventory query routes
had been disabled at initialization. Study setup mixed protocol and assignment
fields without a missing-requirements list. The study screen lacked progress
counts, displayed historical studies as development reviews, and hid most report
provenance in raw JSON.

| Section / route | Component | Existing API | Distinct purpose |
| --- | --- | --- | --- |
| Thesis Evaluation: root or `?pilot=expert-validation` | ExpertStudyWorkspace | `/api/expert-validation` | Assigned independent reviews, frozen predictions, adjudication, scoring and exports |
| Individual Case Review: `?pilot=individual-review` | UnifiedExpertWorkflow | `/api/review`; library `/api/stage2c/queue` | Single-image independent or assisted review, separately versioned |
| Dataset Management: `?pilot=dataset-validation` or `?pilot=expert-correction` | ExpertCorrectionWorkspace | `/api/expert-correction` | Review and correct existing proposals |
| Source-quality inventory: `?pilot=dataset-inventory` | DatasetValidationQueue | `/api/dataset-validation` | Source suitability/eligibility review |
| Model Testing: `?pilot=upload-testing` | Intake + PerioKptPreviewPanel / GingivitisPreviewPanel | `/api/image-intake/validate` and existing preview APIs | Modality-checked exploratory uploads, not study enrollment |
| Perio-KPT audit: `?pilot=perio-kpt-expert-review` | PerioKptExpertReviewPanel | `/api/perio-kpt-expert-review` | Existing landmark placement verification |
| Separate BRAR tool: `?pilot=ground-truth-v1` | GroundTruthPilotPanel | `/api/ground-truth-pilot` | Separate label-verification pilot; not part of the radiographic study |

Specialized tools are retained under Dataset Management's expandable audit links.
No correction records are promoted into formal study references.

## Design and implementation

The application now starts at Thesis Evaluation, with four shared navigation
destinations and explicit descriptions. Existing storage and deep links remain.
The study workspace reuses its existing setup, editor, comparison, case controls
and exports. A six-step overview adds next actions, assignment/image counts,
frozen checkpoint identities, blocked-scoring reasons and stale-match warnings.

`GET /api/expert-validation/studies/{study_id}/progress` is additive and read-only.
It uses existing authorization, eligibility, submission, adjudication and
correspondence records. It returns counts/status flags, not annotations, source
labels or model outputs. It never invokes release, inference, reporting or writes.
The existing report endpoint releases completed cases; therefore automatic progress
loading deliberately does not call it. Report/export side effects are explained
beside the explicit buttons.

Protocol scoring permission is distinguished from prediction/correspondence
availability. A protocol gate may permit scoring while individual measurements
remain unavailable. Empty studies show no evaluation data. Reports are generated
on demand, and refreshed records invalidate the displayed report. The stepper
only marks a report generated during the current screen session; it does not
invent a persisted report-completion event.

Setup shows missing fields and actual account choices. Approval is described as
operator-recorded, with server validation still authoritative. Privacy clearance
is recorded per image, not assumed from the manifest. No account, study, import,
qualification or approval was created by the redesign.

The reviewer view identifies the study, case, role, own submissions and release
state; saving is disabled after recorded release. The original annotation editor
and original-pixel placement remain intact. Reports group protocol, source
partitions, exposure history, model hashes, assignments, references, exclusions,
metrics and limitations. Blocked reports omit the numerical model-metric table;
independent agreement and progress remain available.

## Changed implementation files

- `frontend/src/AnnotationApp.tsx`
- `frontend/src/components/ThesisNavigation.tsx` and `.css`
- `frontend/src/features/expert-validation/ExpertStudyOverview.tsx`
- `frontend/src/features/expert-validation/ExpertStudyWorkspace.tsx` and `.css`
- `frontend/src/features/expert-validation/ExpertStudySetup.tsx`
- `frontend/src/features/expert-validation/ExpertStudyReport.tsx`
- `frontend/src/features/expert-validation/expertValidation.ts`
- `backend/app/expert_validation.py` (additive progress route only)
- `backend/app/expert_validation_progress.py`
- `backend/test_expert_validation_progress.py`
- `backend/test_expert_validation_browser.py`
- `backend/test_review_foundation_browser.py` (explicit individual-review route)

## Boundaries

No model architecture, weights, metric formulas, reference policy, split, pilot
manifest, source file or study record was changed. API responses and exports keep
their existing contracts; the new progress endpoint is additive. Blinding,
exposure/duplicate guards and mandatory/optional adjudication policies remain
server-enforced. Historical pilot results are not independent final validation.

Progress is a server snapshot refreshed when the study opens, after local actions,
or through Refresh case status. It is not a live multi-user subscription. If
another reviewer saves in another browser, refresh to see their latest progress.
New accounts, actual approval, privacy clearance and launching the pilot remain
operator tasks. Patient independence remains UNVERIFIED.

## Verification completed

From `backend`:

```powershell
.venv/Scripts/python.exe -m pytest test_expert_validation_progress.py test_expert_validation.py test_historical_expert_pilot.py test_expert_local_access.py -q -p no:cacheprovider --basetemp=../artifacts/pytest-tmp/guided-study-backend
.venv/Scripts/python.exe -m pytest test_expert_validation_browser.py test_review_foundation_browser.py test_dataset_validation_browser.py test_expert_correction_browser.py -q -p no:cacheprovider --basetemp=../artifacts/pytest-tmp/guided-study-browser-final
```

- Backend: **40 passed**, two existing dependency deprecation warnings.
- Browser workflows: **5 passed**, two existing dependency deprecation warnings.
  Includes historical and legacy studies, independent single-image review,
  source-quality queue and annotation correction. Study tests verify navigation
  across all four main sections, a 390-pixel viewport without horizontal overflow,
  independent blinding, the read-only overview, blocked metrics and export.
- `npm.cmd run test:annotation` from `frontend`: **14 passed**.
- `npm.cmd run build` from `frontend`: **passed**; existing large-bundle warning
  remains (main bundle approximately 660 kB before compression).
- Scoped tracked-file `git diff --check`: passed; only line-ending notices.
- Source-file SHA-256 checks against the unchanged prepared pilot manifest: all
  selected images match; 30 images / 60 expected assignments; **0 persisted studies**.

Browser screenshots and synthetic export ZIPs are under
`artifacts/pytest-tmp/guided-study-browser-final/`. Desktop and mobile screenshots
were inspected. Test records/predictions are isolated synthetic fixtures, not
expert data or research performance results. The first historical browser run
failed on a misencoded dash in a test text locator; correcting the locator yielded
the final passing run. Browser execution and Vite builds used approved runs outside
the sandbox because of the known local runtime/configuration restrictions.
