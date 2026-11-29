# BRAR modelling frozen - 2026-11-06

BRAR model development is closed. The final result is the ordinal ResNet-18 holdout run below. The holdout is a second historical exposure and is reported only as corroborative; no post-holdout tuning is permitted.

## Final interpretation

- Five-fold development CV (839 Training + Validation images): macro-F1 approximately 0.59 and QWK approximately 0.50.
- Historical holdout (149 images): macro-F1 0.582 (95% image-level bootstrap CI 0.493-0.664), QWK 0.511 (0.392-0.628), ordinal MAE 0.416 (0.335-0.503).
- The CV macro-F1 (0.590) and QWK (0.498) fall within those holdout intervals. The historically exposed holdout is therefore compatible with the CV results, pending the stated image-level/bootstrap and exposure caveats.
- Grad-CAM uses nine preselected, correctly classified Validation images only. It is qualitative attention evidence, not lesion localization.

This supports whole-panoramic severity grading only. It does not support localization, lesion mapping, treatment, progression, clinical-data fusion, or the 0.82 macro-F1 target.

## Frozen provenance (SHA-256)

| File | SHA-256 |
| --- | --- |
| `models/brar_holdout_ordinal_second_test_exposure_2026-10-30/best.pt` | `9ABFF7E62985781C73EEEDD5DE6012749CD3C3A5ED7188C5DE3E6D07427BBD0F` |
| `models/brar_holdout_ordinal_second_test_exposure_2026-10-30/config.json` | `4D2DAD244E758D69E48177376E68888234B07F4BE4EF8C74D8DB327FEB6777E9` |
| `models/brar_holdout_ordinal_second_test_exposure_2026-10-30/metrics.json` | `23900A97BD965F3BDAE17DBB557AAD5DF5A8E1C73F4EBC8F2CFE7EFDAA6A6E96` |
| `models/brar_holdout_ordinal_second_test_exposure_2026-10-30/test_predictions.csv` | `FB80660ADBE50B923380C1FDABE8742CC564CB7177FF79792A5EAA88FBC81A59` |
| `dataset/brar/brar_split_manifest.csv` | `5270740B154232179E812D0BAE342B4B500260C606DDE237E7FA173F01CCF0EC` |
| `scripts/brar/train_cv.py` | `E8585BC3D398F5ECB4340ADC2F47F67F7921515961CFDE6EF2494B4DBE900925` |
| `scripts/brar/gradcam.py` | `D4BE168D6069249E434195916FBE4AEE6F2B8008ED44BE032B1089ACD60ADE53` |
| `scripts/brar/evaluate_predictions.py` | `413A9388FB14D5BA06F59AA63F1C304EE5D793B37CF26C53AD629F121C38129F` |

## Required limitations

- Patient identifiers are unavailable; patient-level independence and leakage are `UNVERIFIED`.
- Intervals resample images, not patients.
- The test partition has historical second exposure.
- The checkpoint epoch was selected on Validation.
- Shortcut learning is not excluded: the descriptive age-only and image-statistics audits were approximately 0.42 and 0.37 respectively.
- Any later BRAR work must be a separately named study with new outputs and must not revise this frozen result.

## Evidence provenance (SHA-256)

| File | SHA-256 |
| --- | --- |
| `models/brar_cv_ordinal/cv_results.json` | `457F06B11435AE73450661D908A40BED9E6EA1389F0923F1F98AADDC373C4F92` |
| `models/brar_cv_ordinal/oof_predictions.csv` | `CE3CC8560A77CF21D261A3ED61A300C5DC4016EFCD5BAC3917B670E0B0E34890` |
| `models/brar_cv_ce/cv_results.json` | `E1162DD330C8CA4CB9680596894F590A68D7E721C76AF9853017070DD2B44975` |
| `models/brar_cv_ce/oof_predictions.csv` | `D1C3DEF0AAE2792ABBF9A40590B437AC6C7EDC2F6DDC68B1923AC5299A97153D` |
| `artifacts/brar-shortcut/shortcut_audit.json` | `47629FAA621C2F4C2C553BDE03867584B8F2282A15A9D0E84914EEB6242A302F` |
| `artifacts/brar-eval-2026-10-30/evaluation_report.json` | `29370EEF4E82702CF6E1B6D3AA7DA60E04EA263F2D7D23F59F16DC5F44A0EDF9` |
| `artifacts/brar-eval-2026-10-30-age-ci/evaluation_report.json` | `1EEED862FB111877210FF1646CB7BF70AAD168298AA43C73CB6A1DF28B27286B` |
| `artifacts/brar-holdout-eval-2026-11-06/evaluation_report.json` | `135BBC34085663D4162DE3A68A457FCD36E9A812714C220A5F9BAADAF904A97E` |
| `artifacts/brar-gradcam-final-2026-11-06/gradcam_summary.json` | `DCD66684509B38E95B12001D603C0760A9EB582B1AB167CF1CCD336BE194F155` |

## Runtime environment and source status

- Freeze commit: `9f94e5a7609f24f53b475ba37e9375ebf7db0e09` (tag: `brar-frozen-2026-11-06`; retargeted if this log is amended).
- Environment inventory: `reports/brar_environment_2026-11-06.txt`.
- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU; driver `610.88`.
- Core packages: Python environment with `torch==2.14.0+cu126`, `torchvision==0.29.0+cu126`, and `xgboost==3.4.1`.
- The default PyTorch cache did not contain `resnet18-f37072fd.pth` at freeze time. Its exact pretrained-weight hash is therefore `NOT AVAILABLE`.
- `scripts/brar/train_cv.py` is an uncommitted file in this checkout and has no Git history available here. Whether it is byte-identical to the historical CV and holdout trainer is `UNVERIFIED`; its current hash is recorded above. The saved model configuration, prediction files, and output evidence remain the authority for the completed runs.

## Grad-CAM assessment limit

The maps were not assessed by a dental expert. They remain qualitative attention maps and are not evidence of lesion localization.
