# DRAFT — Perio-KPT decoder inference protocol v1

Status: **UNCOMMITTED DRAFT; NOT AUTHORIZED TO RUN**. This document must be finalized only after independent review of `legacy_evaluator_v1` and then committed before inference.

## Aim

Test whether local, post-hoc decoding of the same checkpoint heatmaps improves CEJ/bone localization or derived RBL over integer argmax. This is an inference-only, Validation-only comparison; it neither retrains a model nor establishes a clinical measurement or staging rule.

## Eligibility and exclusions

- Eligible inputs: the pinned validation objects for the selected development checkpoint and fold only.
- Exclude the 18-image Perio-KPT holdout, all expert-annotated images, all calibration data, and any Test labels or Test prediction outputs.
- `PATIENT_INDEPENDENCE: UNVERIFIED`. Results are image/object-level development results and must not be described as patient-independent.

## Frozen candidate grid

All candidates are decoded from the same in-memory sigmoid heatmaps and the same valid-content mask in one model-forward pass. The baseline is integer argmax.

| Candidate | Fixed settings |
| --- | --- |
| `argmax_integer` | Valid-content-masked integer argmax. |
| `quadratic_r1` | Local 3 x 3 (`r=1`) quadratic sub-pixel refinement around the masked integer argmax; fall back to argmax if the neighborhood is incomplete, ill-conditioned, or its fitted optimum falls outside the 3 x 3 window. |
| `softargmax_r3_t{0.05,0.10,0.20,0.50}` | Local 7 x 7 (`r=3`) probability-weighted soft-argmax around the masked integer argmax, with probability sharpening `p^(1/T)` followed by normalization, for the four listed temperatures. Fall back to argmax if the local valid mass is zero. |

The candidate names, radius, temperatures, fallback rules, valid-content masking, checkpoint SHA-256, manifest SHA-256, and evaluator SHA-256 must be emitted in the output artifact.

## Prespecified outputs

For each candidate, retain a row-level table keyed by record ID, class, landmark, and surface. Record baseline and candidate coordinates, displacement in pixels, target availability, root assessability, and canonical-evaluator outcomes.

Report the following on the identical valid validation population for every candidate:

- Per-landmark CEJ-m, CEJ-d, BL-m, and BL-d: count, NME, PCK@0.05 and PCK@0.10.
- CEJ combined and bone-level combined: macro-average NME and PCK across their available landmark channels.
- Per surface (mesial and distal): paired-assessable count, RBL MAE in percentage points, bias, and unassessable rate, using the reviewed canonical evaluator.
- Decoder displacement: for each soft-argmax candidate, fraction of available landmarks whose distance from integer argmax exceeds 1 px and exceeds 2 px; include median and p95 displacement.
- The canonical integer-argmax baseline must be reported from this same run and compared with the retained historical 41.293904 only as a provenance check, never as an eligibility criterion.

## Selection rule

The baseline is retained unless a candidate satisfies **both** conditions relative to integer argmax on the same rows:

1. strictly lower combined CEJ/bone macro-average NME; and
2. strictly lower pooled mesial-plus-distal RBL MAE.

Among candidates satisfying both conditions, choose lowest combined CEJ/bone macro-average NME; break an exact tie with lower pooled RBL MAE, then higher combined CEJ/bone PCK@0.10, then the lower-complexity order `quadratic_r1`, `softargmax_r3_t0.50`, `softargmax_r3_t0.20`, `softargmax_r3_t0.10`, `softargmax_r3_t0.05`.

If no candidate meets both conditions, retain `argmax_integer`. Report all variants regardless of selection. This rule does not authorize retraining, holdout scoring, or a clinical claim.

## Execution lock

The future run script must fail before checkpoint loading unless all of the following are supplied and match its checked files:

1. this protocol's Git commit hash;
2. the independently reviewed evaluator file SHA-256 and fixture SHA-256; and
3. a finalized evaluator addendum that records U3, U4, and U8 dispositions, reviewer name, and review date.

It must also reject a manifest containing the frozen holdout IDs or expert-annotated IDs. The run output must repeat these hashes, the commit, checkpoint hash, manifest hash, exclusion counts, and `holdout_predictions_scored: false`.

## Pre-run checklist

- [ ] Independent reviewer has signed the evaluator pack.
- [ ] Final dated evaluator addendum exists; prior reports and the first addendum remain unchanged.
- [ ] Reviewer disposition on U3/U4/U8 is recorded, including any v2 item.
- [ ] Protocol is committed; its commit hash is inserted into the execution command/configuration.
- [ ] Evaluator file set and Git commit are recorded with the evaluator hash.
- [ ] Validation manifest, checkpoint, holdout exclusions, and expert-image exclusions have been verified.
