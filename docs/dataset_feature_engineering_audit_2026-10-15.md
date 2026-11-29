# Dataset integrity and feature-engineering audit

This is a preparation record only. No source labels, source images, frozen folds,
or checkpoints were changed, and no training was run.

## Perio-KPT

The Gate 1 audit reports 193 unique radiographs: 175 development and 18 holdout.
There are 773 valid annotation rows and two quarantined rows. The five-fold
manifest is radiograph-level and patient IDs are unavailable.

The standard-box and rotating-box experiment copies must remain grouped with
their original radiograph. They are derived/augmented views, not independent
radiographs and must never be split across folds. The 18-image holdout remains
untouched.

Class imbalance is substantial: single-root 385, double-root 160, triple-root
34, ARR 51, and PLS 143 in the Gate 1 valid inventory. Triple-root and distal
landmarks require stratified reporting and class-aware sampling, but not invented
labels. Image24 object-3 and Image190 object-2 remain quarantined.

Recommended auxiliary features for a future model run:

- normalized tooth-axis coordinates;
- root-class conditional landmark applicability;
- mesial/distal separation;
- CEJ -> bone-level -> root ordering;
- normalized CEJ-to-bone and CEJ-to-root distances;
- valid-content/padding mask.

These should be auxiliary inputs or losses. They must not replace image evidence
or create labels for unavailable landmarks.

## DenPAR

The repository contains split-specific annotation directories with 650 training,
150 validation, and 200 testing keypoint records, plus tooth-wise and
radiograph-wise masks. The training/validation/test image-to-annotation mapping
must be checked before any new split because the training images are stored
separately from the validation and test image folders.

Recommended auxiliary features are tooth-axis coordinates, CEJ-to-apex scale,
bone-line orientation, and anatomical ordering/inside-tooth consistency. These
should be used as auxiliary geometric losses or post-prediction validity checks.

Synthetic radiographs are not justified until the image-record mapping and
annotation consistency are verified.

## Gingivitis

The cleaned image-level split contains 707 training, 180 validation, and 174
test images. Region counts are:

| split | MGI0 | MGI1 | MGI2 | MGI3 | MGI4 |
|---|---:|---:|---:|---:|---:|
| Training | 232 | 1,201 | 2,112 | 3,254 | 1,685 |
| Validation | 29 | 304 | 770 | 747 | 310 |
| Test | 33 | 290 | 875 | 689 | 201 |

The main issue is rare/weak MGI0 and MGI1 supervision. Existing training code
already applies mild brightness, contrast, saturation, blur, and horizontal-flip
augmentation to training images only. Do not synthesize artificial gingival
redness yet; obtain or review more real low-grade examples first.

## Required order before training

1. Verify DenPAR image/annotation identity mapping and duplicate hashes.
2. Preserve the Gate 1 source-grouped Perio-KPT manifest.
3. Complete blinded expert review of rare and ambiguous Perio-KPT labels.
4. Implement the auxiliary geometry features with unit tests.
5. Add point/box-consistent mild augmentation to the Perio-KPT training loader.
6. Run a smoke test, then a controlled pilot; do not use synthetic data unless a
   measured class shortage remains after these steps.
