# Legacy evaluator v1: independent-review pack

## Purpose and boundary

This is a reproducibility review of the historical Perio-KPT evaluator only. It does not validate a clinical measurement rule, model performance, calibration, or staging. No holdout prediction was scored.

Review these frozen artifacts:

- Fixture: `backend/golden_evaluator_fixtures_legacy_v1.json` (`8B75B0D6EC5EC8FC1142C7D0B8F715E89E007B8125601D9CF7182C78DD994C03`)
- Canonical adapter: `backend/app/perio_kpt_landmarks/legacy_evaluator_v1.py` (`A7C96AE7DAC722BAC33DE0CF06964C39D38F3721726DB4C9BD16AF133C7EB382`)
- Parent decision report: `artifacts/perio-kpt-landmarks/gate5/legacy_evaluator_v1_decision_report_2026-11-24.json`
- Follow-up audit: `artifacts/perio-kpt-landmarks/gate5/legacy_evaluator_v1_addendum_2026-11-24.json`

The conformance command passed: `102 passed`. RBL fixtures execute against both historical RBL copies. Object-level NME/PCK has one exposed summary implementation, so its fixture coverage is regression coverage rather than independent implementation parity.

## Fixture derivation

The fixture records hand-derived geometry cases: Euclidean CEJ-to-BL numerator, root-axis denominator, 1.25 projection gate, 5-pixel minimum root, and root-class landmark layouts. Expected values must be checked from those definitions, not accepted merely because current code returns them.

## Observed legacy behavior requiring an intent decision

| Topic | Observed behavior | Reviewer question |
| --- | --- | --- |
| U3 | Missing landmarks take precedence. A non-finite CEJ or root is `invalid_root_length`; a non-finite BL with finite root is `non_finite_geometry`. | Is this status precedence intended? |
| U4 | If no root pair is available, object mean root length and NME are absent. | Is exclusion from root-normalized NME intended? |
| U8 | RBL bias is prediction minus ground truth. Generic RBL output reports `unassessable_rate`; coverage belongs to threshold-sweep output. | Are these sign and reporting conventions intended? |

These are regression locks, not correctness proofs. If a behavior is not intended, record a v2 finding. Freeze legacy behavior only where historic artifacts require it.

## Required checks

- [ ] Each fixture derivation recomputes from the written definition.
- [ ] Geometry, availability, status, and aggregation conventions match the intended legacy definitions.
- [ ] No expected value was obtained by executing the implementation under test.
- [ ] The unresolved list is complete, including U3, U4, U8 and the historical 41.15 vs 41.29 pixel-error discrepancy.

## Historical discrepancy

The retained prediction file reproduces 41.293904 pixel error over 703 available landmarks. The separate 41.146218 re-evaluation did not retain row-level predictions, so the discrepancy is unresolved. It does not block future decoder work, provided that a decoder pass recomputes and records its own canonical baseline from pinned inputs.

## Reviewer sign-off

Reviewer name: ______________________________

Role / independence from implementation: ______________________________

Date: ______________________________

U3: [ ] intended  [ ] not intended / v2 finding  Notes: ______________________________

U4: [ ] intended  [ ] not intended / v2 finding  Notes: ______________________________

U8: [ ] intended  [ ] not intended / v2 finding  Notes: ______________________________

Fixture review: [ ] approved  [ ] revisions required

Signature: ______________________________
