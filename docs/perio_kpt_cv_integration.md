# Perio-KPT cross-validation integration

The two supplied runner attachments were byte-identical. Installed runner:
`backend/train_perio_kpt_cv.py`; tests: `backend/test_train_perio_kpt_cv.py`.

## Changes from the supplied runner

- Geometry equivalence now imports the actual project `calculate_rbl` and `rbl_indices`, rather than a frozen copy; 4,000 randomized cases remain.
- Dataset adapter lives in `app/perio_kpt_landmarks/cv_data.py` so Windows spawn workers can pickle it. Original dataset/model/loss code is unchanged.
- Partial gradient-accumulation groups use their actual size.
- v2 AMP uses the existing v2 pilot settings (initial scale 128, growth interval 1000). The initial default-scale v2 smoke stopped on non-finite gradients.
- Output directories retain a configuration and manifest-file hash. Changed configurations, including smoke versus full training, require separate output directories.
- Final holdout rejects smoke mode and incomplete checkpoint sets and acquires an exclusive output-local lock before inference. A failed attempt remains locked; this does not provide a global lock across copied output directories.
- Duplicate reporting is correctly called byte-identical: manifest hashes are file hashes, not decoded-pixel hashes. Re-encoded pixel twins need a separate pixel audit.

## Validation

25 tests passed locally, including live geometry parity, configuration/manifest guards, spawn pickling and partial accumulation. The supplied file contains 19 tests; the claim of 63 across four pairs could not be verified from these attachments.

v1 CUDA AMP smoke completed using two Windows workers, five training batches and limited evaluation, writing `artifacts/perio-kpt-landmarks/cv/integration-smoke-v1/cv_summary.json`.
v2 CUDA AMP smoke also completed with batch 2, accumulation 2 and two Windows workers after matching the pilot AMP settings; report: `artifacts/perio-kpt-landmarks/cv/integration-smoke-v2-scale128/cv_summary.json`.

The first v1 smoke predates the configuration guard and must not be reused for full training.

Smoke metrics are pipeline diagnostics, not model performance evidence. No full cross-validation or final holdout scoring was requested or performed in this integration.

## Running

Run from `backend/` with `.venv/Scripts/python.exe`. Use distinct output directories for each architecture, configuration and smoke/full mode. Preserve the official fold manifest. The supplied defaults are 40 maximum epochs and patience 6; pass `--epochs 50 --patience 10` explicitly if using that protocol.

```powershell
.\.venv\Scripts\python.exe train_perio_kpt_cv.py --output ../artifacts/perio-kpt-landmarks/cv/v1-smoke-new --arch v1 --amp --smoke
.\.venv\Scripts\python.exe train_perio_kpt_cv.py --output ../artifacts/perio-kpt-landmarks/cv/v2-smoke-new --arch v2 --batch 2 --accum 2 --amp --smoke
```

The subsequently supplied `backend/audit_perio_kpt_folds.py` and its tests are now integrated. The local audit with `--phash` completed with expected exit code 1 (problems found); report: `artifacts/perio-kpt-landmarks/audit/fold_audit_2026-10-31.json`.

- Manifest hash reproduced; no structural problems; 193 verified images, no missing files or source hash mismatches.
- Exact byte duplicates Image92/Image96 cross train/validation in folds 2 and 4.
- pHash also flags Image125/Image73 across those folds. This is a candidate similarity finding requiring review, not confirmed identity.
- No exact or pHash-detected holdout/development overlap. This does not establish patient independence.
- Rejected rows: Image190 (box outside image), Image24 (unexpected value count).
- Development structural RBL-band surface counts: 454 below 15%, 423 from 15% through 33%, 136 above 33%. These are not disease diagnoses.
- The audit reads holdout annotations for descriptive inventory. No checkpoint predictions or holdout performance scoring were performed.

Fixed duplicate-label group lookup to check all groups and corrected the console summary so exact leaks are not repeated as additional near-duplicate findings. Exact SHA-256 checks compare file bytes, not decoded pixels. The audit's `clean` flag covers leakage, structure and file integrity; rejected rows are separately reported and must still be reviewed. Sources and fold assignments remain unchanged.

v1 uses ground-truth classes, so its class accuracy is not classifier performance. Jittered validation boxes remain a Condition B proxy. Band agreement describes structural RBL bands, not validated disease staging. Patient independence remains UNVERIFIED. The holdout path has not been exercised on real holdout data. Source-integrity verification reads source file bytes, including holdout sources, but performs no holdout scoring.

## Diagnostic comparison method

The offline diagnostic compares each model fold with a constant fitted as the median of assessable ground-truth RBL values in the other validation folds. It scores both on only those surfaces where both ground truth and the model prediction are assessable. This is a matched-surface comparison; the fitting and scoring populations are therefore not identical. The report asserts that validation image IDs are disjoint across folds and exhaust the manifest development set before making this comparison.

Both Euclidean and exploratory axial-projection RBL definitions are evaluated separately. Confidence intervals for MAE and band-accuracy differences resample complete `(fold, image)` clusters, preserving each image's surfaces. Because patient identifiers are unavailable, these are image-level—not patient-level—intervals. RBL bands are structural measurement bands, not clinical staging or diagnosis. The 18-image holdout remains unscored until the measurement and evaluation policy is frozen.

Gingivitis connected-evaluation cropping and DenPAR checkpoint rescoring remain separate outstanding work.
