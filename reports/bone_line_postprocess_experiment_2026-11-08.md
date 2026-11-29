# Bone-line post-processing experiment — 2026-11-08

## Pre-registered experimental protocol

- Checkpoint: frozen `bone_line_resnet18_unet_384_v3_tol9/best.pt`.
- Data: frozen 147-image Validation ID list only. Testing is unsupported.
- Baseline: raw thresholded probability mask at the checkpoint's fixed 0.65
  threshold.
- Candidate: remove connected components smaller than four pixels, then apply
  morphological skeletonisation. This tests whether removing small
  false-positive regions improves line precision without a model retrain.
- Metric: tolerance-aware F1 at the established nine-pixel 384-pixel radius,
  with precision, recall and bidirectional mean distance reported.
- No threshold sweep, candidate selection or model replacement is allowed.

The candidate is display/measurement post-processing only. It cannot establish
clinical performance and will not replace v3 unless a future separately
approved decision rule permits that.

## Result

The candidate did not improve under the fixed protocol and is rejected.

| Output | Precision | Recall | F1 | Pred-to-GT mean px | GT-to-pred mean px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw thresholded v3 mask | 0.873 | 0.861 | 0.867 | 7.65 | 10.21 |
| Cleanup plus skeleton | 0.818 | 0.849 | 0.834 | 10.13 | 11.70 |

This run read 147 frozen Validation records and no Testing records. These
metrics compare the two output forms within this experiment; they are not a
replacement for the separately frozen v3 checkpoint report, whose evaluation
details differ. No further bone-line tuning follows from this result.
