# Dr Ruiz Annotation Completion Record

## Completion status

Dr Pinky Ruiz completed the frozen local expert annotation assignment on 24 November 2026. The latest record for each assigned case is submitted and passes the active backend validation rules.

## Verified coverage

| Dataset | Assigned | Valid submitted |
| --- | ---: | ---: |
| Perio KPT | 18 | 18 |
| DenPAR | 12 | 12 |
| BRAR | 15 | 15 |
| Gingivitis MGI | 15 | 15 |
| **Total** | **60** | **60** |

## Partition membership and case selection

The 60-image assignment was frozen before review. It was assembled from four dataset-specific partitions; it was not selected using model performance, and the frozen membership was not changed after review began.

| Dataset | Partition membership | Cases | Selection rule |
| --- | --- | ---: | --- |
| Perio KPT | Verified holdout test, standard-box images | 18 | All verified images in the frozen Perio KPT holdout set. |
| DenPAR | Verified historical Testing images | 12 | The first 12 verified images after ordering by `SHA256(pilot-v1 + stable source ID)`. No performance, category, or representativeness selection was used. |
| BRAR | Prepared 45-case blinded pilot manifest | 15 | Seeded random sample using seed `20261104`: five cases from each published BRAR level. |
| Gingivitis MGI | Frozen Test split | 15 | Up to four images from each exact source highest-MGI category, ordered by frozen record ID. Shortfalls were retained and were not filled from another grade or split. |

### MGI Test split allocation

The source Test split contained no highest-MGI0 images and only three highest-MGI1 images. The final allocation was therefore three MGI1, four MGI2, four MGI3, and four MGI4 images. No MGI0 image was substituted from another partition.

### BRAR blinded allocation

The BRAR sample comprised five blinded images per published level: five Level 1, five Level 2, and five Level 3. The review interface did not disclose the published level to the reviewer during annotation.

### Frozen membership evidence

The frozen assignment and case-level source-image hashes are recorded in `artifacts/local-expert-quiz-v1/session_freeze.json`. The selection rules and source-manifest hashes are recorded in `artifacts/local-expert-quiz-v1/assignment_manifest.json`.

## Verification basis

The verification checked Dr Ruiz's latest append-only review record for every case against the frozen assignment, source image, and active backend submission rules. There were no drafts, missing records, or invalid submitted records at the time of verification.

Earlier drafts and revisions remain preserved in the append-only record history; this completion status does not overwrite them.

## Annotation audit report

Generated from the latest submitted record for each case on 24 November 2026. This report excludes source labels and model outputs.

### Review completion

| Measure | Count |
| --- | ---: |
| Assigned images | 60 |
| Submitted images | 60 |
| Unreviewed images | 0 |
| Images marked not assessable | 0 |

### Localized radiographic bone loss annotations

| Measure | Count |
| --- | ---: |
| Labeled tooth surfaces | 224 |
| Present | 95 |
| Absent | 111 |
| Indeterminate | 18 |
| Not assessable | 0 |
| Missing surface labels | 0 |
| Expert created | 224 |
| Expert corrected | 0 |
| Existing annotation accepted | 0 |

### Bone loss pattern and derived RBL

| Measure | Count |
| --- | ---: |
| Pattern labels | 224 |
| Horizontal | 14 |
| Angular vertical | 3 |
| Indeterminate pattern | 207 |
| RBL values available | 95 |
| RBL unavailable because visible landmarks were incomplete or invalid | 129 |

RBL is reported as a percentage derived from visible CEJ, crest, and linked root-apex landmarks. It is research geometry, not a clinical diagnosis, stage, grade, prognosis, or progression measure.

### Image level annotations

| MGI category | Images |
| --- | ---: |
| MGI0 | 7 |
| MGI1 | 7 |
| MGI2 | 1 |
| MGI3 | 0 |
| MGI4 | 0 |
| Missing MGI label | 0 |

| BRAR level | Images |
| --- | ---: |
| Level 1 | 5 |
| Level 2 | 7 |
| Level 3 | 3 |
| Missing BRAR label | 0 |

## Scope and limitations

This record confirms workflow completion and structural record validity. It does not establish clinical correctness, diagnostic accuracy, patient independence, or clinical validation of the annotations.

The local protocol does not define approved severity thresholds. The counts are descriptive and do not establish adequate class representation. The annotations are not automatically approved for training or model evaluation; any downstream use requires its own protocol and provenance review.
