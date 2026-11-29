# Gingivitis dataset exploratory data analysis

Date: 2026-10-24

## Scope and provenance

This read-only EDA was run against the prepared Gingivitis v1 cleaned dataset using the frozen Gingivitis image-level split v2 manifest.

- Dataset: `datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset`
- Split manifest: `artifacts/gingivitis-image-level-split-v2/split_manifest.csv`
- Reproducible audit command: `python scripts/gingivitis/audit_ordinal.py --dataset datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset --split-manifest artifacts/gingivitis-image-level-split-v2/split_manifest.csv --output artifacts/gingivitis-ordinal-audit --image-features`
- Generated records: `artifacts/gingivitis-ordinal-audit/image_records.jsonl`
- Generated image features: `artifacts/gingivitis-ordinal-audit/image_features.csv`
- Audit report: `artifacts/gingivitis-ordinal-audit/audit_report.json`

The labels are YOLO boxes whose source classes 2–6 map to MGI0–MGI4. Structural boxes and ordinal MGI annotations are summarized here; this is not a clinical diagnosis or patient-level prevalence analysis.

## Dataset shape

| Split | Images | MGI boxes | Boxes/image | MGI0 | MGI1 | MGI2 | MGI3 | MGI4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 707 | 8,484 | 12.0 | 232 | 1,201 | 2,112 | 3,254 | 1,685 |
| Validation | 180 | 2,160 | 12.0 | 29 | 304 | 770 | 747 | 310 |
| Test | 174 | 2,088 | 12.0 | 33 | 290 | 875 | 689 | 201 |
| Total | 1,061 | 12,732 | 12.0 | 294 | 1,795 | 3,757 | 4,690 | 2,196 |

Every image had exactly 12 retained MGI boxes and no parsing errors. The overall box distribution is concentrated in MGI2–MGI4; MGI0 is rare (2.31% of boxes overall).

## Split balance

The split distributions are not identical. The proportion of MGI3–MGI4 boxes is 58.22% in Training, 48.94% in Validation, and 42.62% in Test. Mean image-level MGI is 2.585, 2.465, and 2.352 respectively. This should be treated as a potential distribution shift when interpreting validation/test performance, not as evidence of clinical severity differences.

The frozen manifest reports zero retained or cross-split exact-file and exact-pixel duplicate groups. Five near-duplicate candidates were reviewed; zero were confirmed near duplicates and zero remained unresolved. Patient identifiers are unavailable, so patient-level independence is not established.

## Image-level feature summary

Features are audit variables, not clinical features.

| Feature | Mean | SD | Median | Min–Max |
|---|---:|---:|---:|---:|
| Mean luminance | 89.83 | 10.62 | 89.09 | 61.97–119.91 |
| Luminance SD | 34.79 | 2.54 | 34.66 | 24.08–43.50 |
| Horizontal sharpness proxy | 3.75 | 0.43 | 3.67 | 2.62–5.18 |

1,059 images have dimensions 7,286 × 4,863; two have dimensions 6,969 × 4,641. The image-quality variables are suitable for flagging outliers, but no quality threshold or clinical meaning was assigned in this EDA.

## Important ordering signal

The numeric image-ID block is strongly associated with the observed MGI distribution: IDs ≤269 comprise 265 images with mean image-level MGI 1.750, while IDs >269 comprise 796 images with mean 2.784. This is an acquisition/order confound candidate. It must not be described as disease progression, and image ID should not be used as a predictive feature.

There are 962 distinct spatially sorted MGI profiles among 1,061 images. These profiles are analysis-only sorting by normalized box position; they do not provide tooth identities.

## Readiness and limitations

- The audit completed with no label/image parsing errors, and all 1,061 records matched the frozen manifest.
- Fixed 12-tooth identity supervision is **BLOCKED**: tooth identities are unavailable and “not graded” masks are unavailable.
- Patient-independent evaluation is **UNVERIFIED** because patient IDs are unavailable, even though exact/pixel duplicate checks passed.
- The frozen Test split must remain untouched for model selection and threshold calibration.
- No disease diagnosis, staging, CAL, treatment recommendation, progression claim, or patient-independent generalization claim follows from this EDA.

## Recommended next checks

1. Obtain expert tooth-to-box identity mapping and explicit not-graded masks before identity-specific or tooth-level ordinal modeling.
2. Preserve the frozen Test split and report per-MGI metrics with confidence intervals on the image-level, duplicate-controlled protocol.
3. Add acquisition/source metadata or a patient identifier under appropriate governance so patient-grouped validation can be audited.
4. Review low-sharpness and extreme-luminance cases as a quality-control queue, without silently removing them.
