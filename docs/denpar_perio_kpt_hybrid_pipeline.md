# DenPAR to Perio-KPT hybrid bone-line pipeline

This is a research-only, training-opt-in pipeline. No source data or baseline
checkpoint is modified by the inference adapter.

## Ordered stages

1. **DenPAR coarse full-image stage**: produce an image-level bone-line
   overlay and tooth-instance proposals from the existing DenPAR checkpoints.
2. **Tooth crop stage**: use the DenPAR tooth detector's expanded crop for
   each detected tooth instance.
3. **Perio-KPT fine stage**: predict CEJ, mesial/distal bone-level, and root
   landmarks in the crop.
4. **Validity gate**: calculate radiographic geometry only when required
   landmarks, confidence, root length, and projection checks pass.

The endpoint is `/analysis/hybrid-boneline-preview`. It returns the coarse and
fine outputs separately, plus a summary of assessable, uncertain, and
not-assessable surfaces.

## Evidence boundaries

DenPAR bone-line polylines are image-level structural annotations. Perio-KPT
bone-level points are tooth/surface-level annotations. The adapter deliberately
does not claim that a DenPAR polyline belongs to a particular Perio-KPT tooth
or surface. Coarse-to-fine linkage is therefore a review signal only until
expert correspondence is recorded.

The current checkpoints are retained as research baselines. Broader training,
checkpoint replacement, threshold tuning on held-out data, and clinical claims
remain gated. Evaluation should report DenPAR line distance/precision/recall
separately from Perio-KPT landmark error/PCK/RBL MAE or RMSE.
