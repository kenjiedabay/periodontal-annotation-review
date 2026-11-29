# DenPAR exploratory analysis

Read-only, repository-relative analysis. Model training was not performed.

## Image inventory

| Partition | Images | Decoded | Failures | Bone JSON | Landmark JSON | Radiograph masks | Tooth-mask files |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 650 | 650 | 0 | 651 | 650 | 650 | 2882 |
| Validation | 150 | 150 | 0 | 151 | 150 | 150 | 655 |
| Testing | 200 | 200 | 0 | 201 | 200 | 200 | 864 |

## Approved remediation-v2 development scope

| Manifest | Entries |
|---|---:|
| clean_train | 645 |
| clean_validation | 147 |
| clean_historical_test | 198 |

## Findings

- All counted DenPAR images decoded successfully in this run.
- Training images are sourced from `dataset/raw`; the official DenPAR Training directory contains structural annotations but no image files.
- The clean development counts are 645 Training, 147 Validation, and 198 historical exposed Testing entries; 10 source entries were excluded by remediation-v2.
- Structural labels are not disease labels. Disease classification, periodontal-lesion segmentation, clinical fusion, and progression analysis remain BLOCKED.
- Patient-level independence is NOT VERIFIED from the available release and manifests.

See `denpar_eda.json` for dimensions, modes, intensity summaries, annotation-key distributions, and manifest metadata.
