# Legacy evaluator v1: reviewer pack

## Purpose

This is a reproducibility review of a historical Perio-KPT engineering evaluator. It does not ask for a clinical measurement decision, model-performance assessment, calibration review, or staging claim. No patient data or model outputs are included.

Review the synthetic fixture table, fixture JSON appendix, and canonical-source excerpt. Check the arithmetic from the stated definitions; do not rely on executing tests.

## Definitions proposed for review

- RBL numerator: Euclidean CEJ-to-bone distance.
- Root denominator: CEJ-to-root distance.
- Projection gate: `0 ≤ p ≤ 1.25`.
- Minimum root length: 5 pixels.
- NME: landmark Euclidean error divided by the mean available root length in that object.
- PCK: inclusive at NME 0.10 and 0.20.

## Questions requiring an intent decision

| Topic | Current behavior | Please decide |
| --- | --- | --- |
| U3 | Missing required points yield `missing_landmarks`. A supplied non-finite CEJ/root yields `invalid_root_length`; a supplied non-finite bone level with finite root yields `non_finite_geometry`. | Intended or not intended, and why? |
| U4 | No available CEJ/root pair produces no mean root length and no root-normalized NME. | Intended or not intended, and why? |
| U8 | RBL bias is prediction minus ground truth. Generic summaries report unassessable rate; threshold sweeps report accepted coverage. | Intended or not intended, and why? |

## Required checks

- [ ] Recompute selected derivations from the fixture table/JSON.
- [ ] Check that the written definitions and source excerpt agree.
- [ ] Confirm expected values were not derived by executing the evaluator.
- [ ] Note any missing issue, including the unresolved historical 41.15 versus 41.29 pixel-error provenance discrepancy.

Use the accompanying sign-off sheet to record decisions. A not-intended decision may preserve legacy behavior for historical reproducibility while creating a separate v2 item.
