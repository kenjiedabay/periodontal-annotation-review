# Local expert-quiz pre-session record

Prepared on 2026-11-04 before dentist review begins.

## Frozen assignment

The runnable assignment is
`artifacts/local-expert-quiz-v1/assignment_manifest.json`. The application
validates its source-manifest hashes on every use. The preparation command will
not overwrite an existing assignment manifest, and it refuses to change one
after local review records exist.

| Dataset | Assigned images | How chosen |
| --- | ---: | --- |
| Perio-KPT | 18 | All verified images in the protected holdout listed by `artifacts/historical-expert-pilot-v1/manifest.json`. |
| DenPAR | 12 | The first 12 verified historical Testing images after ordering by `SHA256("pilot-v1" + stable source ID)`; no model-performance selection. |
| BRAR | 15 | Five blinded cases per published level, seeded random sample from the prepared 45-case pilot manifest; seed `20261104`. |
| MGI | 15 | Up to four frozen-Test images for each exact highest visible MGI grade. The source Test split has MGI0: 0, MGI1: 3, MGI2: 25, MGI3: 84, MGI4: 62; selection is therefore 0/3/4/4/4. No image from another grade or split filled the MGI0/MGI1 shortfall. |

The 12 DenPAR and 18 Perio-KPT counts are recorded in and validated against the
frozen assignment manifest. This is a historical-reference assignment, not a
representative or independent-final sample; patient independence remains
`UNVERIFIED`.

## Pre-session technical dry run

Five synthetic "not assessable" submissions were made with the test name
`Pre-session technical dry run 2026-11-04`, then moved out of the active review
directory. The archive and technical record are under
`artifacts/local-expert-quiz-v1/dry-runs/20261104T030326Z-technical-dry-run/`.

The automated save path took about 0.20 seconds total. That measures only
technical request handling and is **not** a dentist review-time estimate. A
human time estimate for the letter is `NOT AVAILABLE` until a dentist or test
operator completes a paced five-image review.
