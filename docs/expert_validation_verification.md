# Expert validation software verification

Verified on 2026-10-26. These are software-test results, not clinical validation
or actual thesis model-performance results. All new review fixtures, images,
labels and mocked predictions are synthetic and use isolated temporary stores.

## Final results

| Check | Executed result |
| --- | --- |
| Complete backend suite, including four browser workflows | **190 passed**, 2 deprecation warnings, 132.01 seconds |
| New study backend unit/API tests, separately | **28 passed**, 2 deprecation warnings |
| New two-expert browser workflow and updated legacy blind-first browser workflow, separately | **2 passed**, 2 deprecation warnings, 46.59 seconds |
| Existing frontend annotation tests | **14 passed**, 0 failed |
| TypeScript and Vite production build | **Passed**, 140 modules transformed; Vite warned about a bundle over 500 kB |
| Real checkpoint loading/inference on a synthetic blank image | Mask R-CNN detector **available**, Perio-KPT landmarks **available**, experimental RBL model **available**; 0 detected instances, no model error |

The complete backend run includes the existing dataset-validation and assisted
expert-correction browser tests. No test was skipped in that final run.

## Commands executed

From `backend`:

```powershell
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=../artifacts/pytest-tmp/expert-validation-release --junitxml=../artifacts/pytest-tmp/expert-validation-release-results.xml
.venv/Scripts/python.exe -m pytest test_expert_validation.py -q -p no:cacheprovider --basetemp=../artifacts/pytest-tmp/expert-validation-unit-final
.venv/Scripts/python.exe -m pytest test_expert_validation_browser.py test_review_foundation_browser.py -q -p no:cacheprovider --basetemp=../artifacts/pytest-tmp/expert-validation-browser-confirmed
```

From `frontend`:

```powershell
npm.cmd run test:annotation
npm.cmd run build
```

The real-checkpoint smoke test called
`ConnectedPerioService().predict('synthetic-software-smoke', numpy.zeros((256, 256), dtype=numpy.uint8), detector=ToothSegmentationService())`.
It loaded the existing checkpoints and ran inference without saving a study,
review or prediction record. Its empty detection result is only a software
availability check; it provides no clinical accuracy evidence. Checkpoint files
were confirmed present before this test. No weights were changed or trained.

Machine-readable final suite evidence:
`artifacts/pytest-tmp/expert-validation-release-results.xml`.

Browser evidence is saved in the isolated test folder:
`artifacts/pytest-tmp/expert-validation-browser-confirmed/test_two_expert_browser_workfl0/`.
Its `synthetic-workflow.png` was visually inspected. Its ZIP contains synthetic
test records only and must not be presented as actual research observations.

## Issues encountered and resolved

- The sandbox denied Vite configuration resolution and access to the existing
  Playwright runtime. The affected build/browser commands were rerun outside the
  sandbox with approval; no dependency installation or permission circumvention
  was used.
- Browser testing exposed ambiguous accessible names on quality/assessability
  selects and an uncertainty textarea. Explicit labels were added and verified.
- The existing `test_review_foundation_browser.py` expected a removed dropdown,
  upload entrypoint and segmentation button. The pre-existing application already
  used review-mode cards and a case library. The test was intentionally updated
  to those controls with synthetic library fixtures, retaining blind review,
  reveal, immutable-version, approval and registration-failure coverage. The
  application was not reverted to the old interface to satisfy a stale test.
- The earlier combined run had 186 passes and those two browser failures.
  After correction, the final combined run passed all 190 tests, including two
  additional exposure-index/input-pairing tests.
- Remaining warnings concern the existing Starlette/httpx test-client API and
  AnyIO portal deprecation, plus Vite bundle size. They are not test failures.
- Scoped backend `git diff --check` passed. The broader frontend diff still
  reports a trailing space on a pre-existing upload-preview JSX line; that
  unrelated working-tree change was preserved.

## Coverage and practical limits

Tests verify authenticated roles and assignment boundaries; hidden model and
cross-review data; drafts versus submissions; immutable histories and stale-write
rejection; post-release locking; uncertain/unassessable labels; visible-only
coordinates; original-pixel placement; distinct surfaces and anatomical roots;
duplicate/exposure/patient-overlap gates; final-report exclusions; checkpoint and
source-integrity checks; frozen predictions; correspondence invalidation after
adjudication; calibrated landmark/RBL/mask metrics; categorical and agreement
fixtures; undefined denominators; separate questionnaire data; progression gates;
privacy-conscious export structure; and legacy workflow compatibility.

No actual qualified reviewer assessment, real-study evaluation, patient
independence, remote deployment security, or clinical/progression validity was
established by these software checks. No real reviewer credentials or study store
were created. See `docs/expert_validation_workflow.md` for operator setup,
protocol approval, source auditing, privacy requirements and remaining limits.
