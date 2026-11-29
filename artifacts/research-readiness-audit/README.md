# Research readiness audit

Generated: 2026-10-16T03:21:08.882308+00:00

This is a research-only evidence inventory. It is not clinical validation.

| Task | Status | Evidence |
|---|---|---|
| CNN classification | **evaluated** | models/brar_image/summary.json |
| Clinical-data integration | **evaluated** | models/brar_image/summary.json, models/brar_multimodal/summary.json |
| U-Net structural localization | **evaluated** | models/bone_line_unet_baseline/test_report.json |
| Grad-CAM | **available_qualitative** | models/brar_image/gradcam/manifest.json |
| Leakage controls | **audited** | artifacts/denpar-leakage-remediation-v1/stage2b_gate.json |
| Longitudinal progression prediction | **blocked** | None verified |

## Boundaries

- **CNN classification:** BRAR is patient-level panoramic severity grading, not localized periodontal diagnosis.
- **Clinical-data integration:** The multimodal comparison is limited to the documented BRAR metadata and identical frozen split.
- **U-Net structural localization:** Bone-line overlap is structural annotation agreement, not disease segmentation or clinical bone-loss measurement.
- **Grad-CAM:** Heatmaps are qualitative attention visualizations and are not validated lesion boundaries.
- **Leakage controls:** Public-dataset patient independence is not always verifiable when patient identifiers are unavailable.
- **Longitudinal progression prediction:** No longitudinal pair manifest with same-case anatomy, timestamps, and held-out targets was verified by this audit.
