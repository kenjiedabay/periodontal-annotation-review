# Legacy evaluator v1 — technical review (non-independent)

Status: **TECHNICAL REVIEW ONLY — NOT AN INDEPENDENT SIGN-OFF.** The reviewer participated in preparing the evaluator/fixture work and therefore cannot satisfy the independent-review requirement.

## Scope

Source and test review of:

- `backend/golden_evaluator_fixtures_legacy_v1.json` — SHA-256 `A12774CADE913C5DE1D1DF2F6760B332CBCBE02DD159C2C4E964003735D24A8A`
- `backend/app/perio_kpt_landmarks/legacy_evaluator_v1.py` — SHA-256 `A7C96AE7DAC722BAC33DE0CF06964C39D38F3721726DB4C9BD16AF133C7EB382`
- `backend/app/perio_kpt_landmarks/geometry.py::calculate_rbl` (line 91)
- `backend/train_perio_kpt_cv.py::rbl_from_points` (line 130)

No inference, training, calibration, expert-label analysis, or holdout scoring was performed.

## Reproducibility checks

The following command completed with `102 passed` on 2026-11-24:

```text
backend/.venv/Scripts/python.exe -m pytest test_golden_evaluator_legacy_v1.py test_train_perio_kpt_cv.py --basetemp=../artifacts/pytest-tmp/legacy-evaluator-technical-review-20261124 -p no:cacheprovider -ra
```

The fixture arithmetic is internally independently recomputed by the test reference layer rather than copied from the adapter output. The reviewed derivations cover unequal-root NME, class-0 central-root mapping, Euclidean rather than axial RBL numerator, both projection-gate boundaries, both minimum-root boundaries, missing landmarks, and summary denominators.

RBL fixture conformance exercises both retained RBL implementations. Object-level NME/PCK has only one exposed adapter implementation; this is regression coverage, not a two-implementation parity claim.

## Findings requiring action before independent sign-off

1. **Neutralize reviewer-status wording in the draft fixture.** `definitions_confirmed_by_reviewer` says the definitions are reviewer-confirmed while the fixture status is `DRAFT_PENDING_INDEPENDENT_REVIEW`. Rename it to a neutral label such as `definitions_proposed_for_review` before the independent reviewer receives the final pack. This is documentation only, but changing it changes the fixture hash.
2. **Do not promote this review to approval.** An independent reviewer must recompute derivations and make the intent decisions below.

## Technical recommendations on unresolved items

| Topic | Observed code behavior | Technical recommendation for legacy | Candidate v2 disposition |
| --- | --- | --- | --- |
| U3 | Missing required coordinates return `missing_landmarks`; supplied non-finite CEJ/root yields `invalid_root_length`; supplied non-finite BL with a finite root yields `non_finite_geometry`. | Preserve unchanged if reproducing historical outputs. This is check-order behavior, not a coherent status taxonomy. | Treat as **not intended** for a v2 status taxonomy: retain missing-first precedence, then classify any supplied non-finite coordinate consistently as non-finite geometry. |
| U4 | No usable CEJ/root pair produces no mean root scale and therefore no root-normalized NME values. | Preserve and document as NME undefined rather than zero. | Technically reasonable to keep; an explicit `nme_not_assessable` count would improve reporting. |
| U8 | Signed RBL error is prediction minus ground truth; generic summary reports `unassessable_rate`; threshold sweeps separately report accepted coverage. | Preserve and document. | Technically coherent; keep the sign and name fields explicit. |

The U3 recommendation is not a statement that legacy artifacts are wrong. The retained 106-object/703-landmark prediction file had no malformed available-coordinate rows; that limited audit does not prove absence in all historic artifacts.

## Remaining provenance limitation

The reproducible retained prediction artifact supports 41.293904 mean pixel error. The 41.146218 historical re-evaluation lacks a row-level prediction file, so its difference remains unresolved. This technical review does not select either value as a clinical or model-selection result.

## Required next step

Ask an independent reviewer—someone who did not implement the evaluator or fixtures—to complete the reviewer pack, including an explicit intended/not-intended decision and reason for U3, U4, and U8. Then issue a new final addendum; do not alter the original report or first addendum.
