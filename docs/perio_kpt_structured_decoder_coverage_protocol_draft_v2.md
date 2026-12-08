# DRAFT - Perio-KPT structured-decoder coverage protocol v2

Status: **UNCOMMITTED DRAFT; NOT AUTHORIZED TO RUN.** This document defines
candidate decoding settings only. It does not authorize inference, threshold
tuning, retraining, holdout scoring, or a clinical claim.

## Aim

Evaluate whether broader local-peak candidate sets can retain the v1 decoder's
reduction in mesial/distal collapse while raising accepted Validation coverage.
The v1 decoder was correctly not promoted because it accepted only 33.0% of
its v1 Validation crops.

## Locked inputs and exclusions

- Inputs: pinned fold-0 Validation crops, manifest, and epoch-12 checkpoint
  used in the retained structured-decoder comparison.
- Exclude: all 18 holdout images, expert-review images, Testing data, and new
  labels or label edits.
- `PATIENT_INDEPENDENCE: UNVERIFIED`; outputs are development evidence only.

## Frozen candidates

The baseline is strict v1: top-k 5, NMS radius 8 px, paired separation 5 px,
and at most 20 pair candidates.

| Candidate | Top-k | NMS radius | Pair separation | Pair candidates |
| --- | ---: | ---: | ---: | ---: |
| `coverage_top8_radius6_sep4` | 8 | 6 px | 4 px | 40 |
| `coverage_top10_radius4_sep3` | 10 | 4 px | 3 px | 60 |

Both retain valid-content masking, class-specific root conventions,
CEJ-to-bone-to-root geometry, and the 0.005 ambiguity margin. An ambiguous or
invalid result remains `uncertain` or `not_assessable`; it must not silently
fall back to a displayed argmax coordinate.

## Required outputs

- Candidate configuration, script/evaluator/manifest/checkpoint hashes, and
  Git commit.
- Per-landmark NME and PCK@0.05/PCK@0.10.
- Paired CEJ, bone-level, and root-endpoint collapse rate: predicted pair
  distance under 5 px when target separation is at least 10 px.
- Mesial/distal paired-assessable RBL MAE and bias; geometry-invalid and
  accepted/uncertain/not-assessable counts.
- Row-level baseline/candidate/status output for every Validation crop.

## Selection rule

Retain integer argmax unless a candidate meets all of these on the same rows:

1. accepted coverage >= 70%;
2. CEJ and bone-level collapse rates each <= 50% of integer argmax;
3. combined CEJ/bone PCK@0.10 is not lower than integer argmax; and
4. pooled mesial-plus-distal paired RBL MAE is strictly lower than argmax.

Among qualifying candidates, select higher accepted coverage, then lower RBL
MAE, then higher CEJ/bone PCK@0.10. Otherwise retain argmax and report all
candidates.

## Execution lock

Before any run: independent evaluator review, finalization and commit of this
protocol and decoder code, and recorded commit/hash values in the run config.
The runner must reject holdout IDs and report the exclusion checks.
