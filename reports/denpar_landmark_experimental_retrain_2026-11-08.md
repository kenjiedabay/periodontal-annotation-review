# DenPAR landmark experimental retrain — 2026-11-08

## Status

Exploratory retrain requested by the project owner. This is not the
adviser-gated automatic RBL study, does not alter its stopping rule, and does
not reopen any frozen result.

## Protocol registered before execution

- Candidate: existing whole-image CEJ/apex heatmap baseline (`backend/train_denpar_landmarks.py`), 256-pixel input.
- Data: supplied `Training` partition for fitting and supplied `Validation`
  partition for checkpoint selection. No `Testing` images may be read,
  evaluated, or used for selection.
- Smoke gate: one epoch, batch size 4. Continue only if it completes with a
  finite loss and creates a checkpoint in a new experimental directory.
- Pilot budget after a passing smoke gate: 30 epochs, batch size 4, fixed seed
  42. This is a single-candidate feasibility retrain, not a tuned comparison.
- Evaluation: Validation-only. Any later `landmark_eval.py` report must retain
  its frozen validation IDs and report tooth-relative landmark F1 and S3 MAE.
- Interpretation: anatomical landmark localization and annotation-derived
  geometric error only; not clinical diagnosis, staging, treatment, or
  progression.

## Decision rule

The pilot will be reported regardless of its result. It can motivate a future
adviser-approved comparison, but cannot establish a new automatic-RBL claim or
replace the existing model.

## Completion

- Smoke run: passed. One epoch completed with finite loss (1.2313), a saved
  checkpoint, CUDA execution, and `test_used: false`.
- Pilot: completed the fixed 30 epochs without a numerical or thermal pause.
  The best whole-image validation heatmap score occurred at epoch 29 (macro-F1
  0.4047 under the legacy image-level heatmap metric).
- Frozen-ID Validation evaluator: 147 radiographs, 312 ground-truth complete
  teeth, oracle tooth masks, and the existing bone-line v3 checkpoint. No
  Testing data were read.
  - CEJ F1 at 0.10 tooth length: 0.5772.
  - Apex F1 at 0.10 tooth length: 0.3880.
  - S3 (all predicted) annotation-derived geometric MAE: 14.72 percentage
    points, image-cluster bootstrap 95% CI [12.77, 16.76], at 87.8% coverage
    (548 sites).

These are an exploratory, validation-selected checkpoint's results. They have
no paired interval against the prior checkpoint, use oracle tooth masks, and
do not meet or supersede an adviser-approved stopping rule. They are not a
clinical validation, diagnosis, stage, grade, treatment, or progression result.
