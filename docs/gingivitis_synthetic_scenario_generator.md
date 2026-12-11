# Synthetic gingivitis educational scenario generator

This is a separate, synthetic-only image-editing model. It is not connected to
the MGI classifier or gingivitis detector, and it must never affect their
scores, diagnosis wording, or clinical output.

## Fixed source and direction

The model uses `datasets/sources/gingivitis_longitudinal_synthetic/pairs.csv`.
Each pair has a real baseline image and an expert-reviewed synthetic gum-only
worsening edit. Training creates two paired reconstruction directions:

- `worsening_inflammation`: real baseline to synthetic worsening edit;
- `lower_inflammation_reference`: synthetic worsening edit to real baseline.

The reverse direction only reconstructs the source image under a synthetic
edit. It is an illustrative lower-inflammation reference, not recovery or a
treatment-result prediction.

## Evaluation boundary

Pairs are grouped by `baseline_id` before the 70/15/15 Training, Validation,
and HeldOut split. The training script evaluates only Training and Validation;
the HeldOut partition remains untouched. Validation L1 is an image-recovery
measure for the synthetic edit, not a clinical accuracy metric.

## Release gate

The API always labels results `SYNTHETIC_EDUCATION_ONLY`. Before any generated
image is exposed beside an upload in the frontend, an expert must review a
frozen sample grid for anatomical plausibility and approve the exact patient
facing language. Until that gate is completed, the existing frontend shows
only clearly labelled generic examples.
