# Stage 1 — Data readiness and provenance gate

This report is generated from repository evidence. No model training was performed.

Command: `python backend/data_readiness_audit.py`

## Readiness matrix

| Objective | Status | Evidence summary |
|---|---|---|
| Project-local images | **SUPPORTED** | See report.json |
| Expert-validated periodontal disease classification labels | **BLOCKED** | See report.json |
| Expert-validated periodontal-region masks | **BLOCKED** | No explicit expert-reviewed periodontal lesion/region mask source verified. |
| Tooth masks/localization annotations | **PARTIAL** | See report.json |
| Bone-line/structural annotations | **PARTIAL** | See report.json |
| Landmark/CEJ/apex annotations | **PARTIAL** | See report.json |
| BRAR bone-resorption classification labels and metadata | **SUPPORTED** | See report.json |
| Verified periodontal clinical variables paired with images | **BLOCKED** | See report.json |
| Patient/case-level split independence | **PARTIAL** | See report.json |
| Valid longitudinal cases and time intervals | **BLOCKED** | See report.json |
| Valid progression target/outcome | **BLOCKED** | No verified follow-up outcome/target was found. |
| Progression prediction may be trained and tested | **BLOCKED** | Training gate remains closed until longitudinal eligibility is established. |

## Gates

- **disease_classification:** BLOCKED
- **periodontal_lesion_segmentation:** BLOCKED
- **clinical_fusion:** BLOCKED
- **progression_forecasting:** BLOCKED
- **structural_localization:** PARTIAL

## Safety boundaries

- Counts are dataset-specific and are not combined across label semantics.
- Structural masks, bone lines, and landmarks are not disease labels.
- BRAR is patient-level panoramic bone-resorption grading, not localized periodontal classification.
- Progression forecasting is blocked until matched longitudinal cases, sites, intervals, and targets are verified.
