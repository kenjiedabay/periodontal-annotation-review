# DenPAR top-down landmark experiment — 2026-11-08

## Status

Registered exploratory experiment; no Testing data may be read.

## Candidate and comparator

- Comparator: the completed whole-image CEJ/apex heatmap experiment in
  `artifacts/denpar-landmark-experimental-retrain-2026-11-08`.
- Candidate: a CEJ/apex heatmap predictor trained on one padded crop per
  tooth-mask instance, rather than on the complete radiograph.

## Data and label boundary

DenPAR supplies tooth-wise masks and image-level landmark point lists, but no
stable source identifier linking a point to a mask file. Candidate crop labels
will therefore use the existing evaluator's nearest-mask geometry rule (8 px
for CEJ, 15 px for apex). This is a geometric-proxy correspondence, not an
expert-confirmed tooth/landmark pairing.

## Fixed initial protocol

- Training: frozen Training IDs only; oracle tooth masks provide crops.
- Selection/evaluation: frozen 147-image Validation ID list only; oracle-mask
  crop result first.
- Smoke gate: one epoch, finite loss, and output points in original-image
  coordinates.
- Pilot: one 30-epoch seed-42 run after a passing smoke gate.
- Metrics: `landmark_eval.py` tooth-relative CEJ/apex F1 and S3
  annotation-derived geometric MAE/coverage. A paired image-cluster bootstrap
  is required before any comparative conclusion.
- Predicted-mask condition: deferred until oracle-crop behavior is established;
  it will use the fixed Mask R-CNN checkpoint only and must be reported as an
  end-to-end realism check, not oracle performance.

This experiment cannot diagnose, stage, grade, forecast progression, or plan
treatment, and cannot replace the adviser-gated automatic-RBL study.

## Oracle-crop pilot result

The fixed 30-epoch oracle-crop pilot completed with 2,642 Training crops and
600 Validation crops. It was evaluated on the frozen 147-image Validation ID
list with no Testing use. At fixed prediction threshold 0.5, it did not improve
over the whole-image experimental checkpoint: CEJ F1 at 0.10 tooth length was
0.542, apex F1 was 0.277, and S3 geometric MAE was 20.47 points (95% CI
[17.44, 23.75]) at 56.7% coverage. The planned predicted-Mask-RCNN crop
condition is not run because oracle crops—the more favourable condition—did not
improve in this pilot.
