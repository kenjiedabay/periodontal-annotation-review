# Dataset contents and model training code

Inventory date: **2026-10-26**. All paths are relative to the repository root. This document describes the local checkout, not the complete upstream releases. File counts were inspected directly; annotation statistics attributed to existing reports are identified below. No training was run or source data changed.

## 1. What this project contains

This workspace contains several separate datasets, prepared derivatives, and expert-review records. They do not form one clinically harmonized dataset. The principal model inputs are DenPAR radiographs, Perio-KPT landmark annotations, gingivitis intraoral images, and BRAR panoramic images with metadata. Additional collections are available locally but their presence does not establish that a model was trained on them.

| Dataset | Local contents | Primary role |
|---|---|---|
| DenPAR | Radiographs, tooth masks, bone-line JSON, CEJ/apex JSON, radiograph-characteristics spreadsheet | Tooth segmentation and radiographic structural prediction |
| Perio-KPT | PNG radiographs and pose TXT labels; baseline, standard-box, rotating-box and holdout representations | Tooth/region landmarks and derived radiographic bone-loss measurements |
| Gingivitis image captioning | 1,096 original JPG/TXT pairs, three caption CSV files and RAR archive; 1,061 cleaned images used by the frozen split | Gingival-region detection and MGI ordinal classification |
| BRAR | 988 panoramic JPGs, metadata CSV, annotation protocol PDF, codebook XLSX and ZIP | Supplementary panoramic bone-resorption grading |
| Periapical lesions | 450 JPGs across three device folders and one classification XLSX | Additional lesion collection; integration not established here |
| NHANES periodontitis | 25 XPT tables and one ZIP | Separate tabular collection; not verified as paired with project images |
| Thesis collection | COCO-style apical-periodontitis data, a panoramic YOLO collection and retained archives | Supplementary sources with separate taxonomies |
| MIO | 765 image files in three named folders | Additional folder-labeled collection; provenance and training integration unverified |

**Do not sum these numbers into a unique-patient or unique-image total.** Archives, copied releases, folds, prepared images and source representations can repeat the same image. No new cross-collection hash or patient-identity audit was performed for this document.

## 2. Where the data lives

| Location | Meaning |
|---|---|
| `datasets/sources/` | Source releases, extracted downloads and original archives |
| `datasets/prepared/project_dataset/` | Cleaned images, preprocessing outputs, manifests and prepared training inputs |
| `datasets/review/` | Local review and correction records |
| `artifacts/` | Frozen split policies, experiment outputs, predictions, reports and checkpoints |
| `models/` | Saved models and associated run outputs |
| `MIO Dataset/` | Additional collection currently outside the canonical dataset hierarchy |

See [the dataset catalog](../datasets/catalog.md). Root-level `dataset`, `data`, `DenPAR Radiographs Dataset`, `BRAR Dataset`, `16645076` and `perio-Kpt` are compatibility junctions. In addition, `datasets/sources/perio-kpt` points to `datasets/sources/perio_kpt`. These aliases must not be counted as extra datasets. Existing scripts may still reference them.

## 3. DenPAR: radiographs and structural annotations

Locations:

- Main annotations: `datasets/sources/denpar/Dataset/`
- Training radiographs used by the project: `datasets/prepared/project_dataset/raw/`
- Retained downloaded copy: `datasets/sources/denpar_download_16645076/DenPAR Radiographs Dataset/`
- Duplicate-controlled development manifests: `artifacts/denpar-leakage-remediation-v2/`

The main source tree has 550 JPG files: 150 under Validation, 200 under Testing, and another 200 in the top-level `Images` folder. Its Training folder has annotations but no JPGs. The project's `raw/` folder supplies 650 training JPGs. The retained download contains 1,000 JPG files; it is a retained release copy, not 1,000 additional independent cases.

| Official partition | Project image count | Keypoint JSON | Bone-level JSON files | Radiograph masks | Tooth masks |
|---|---:|---:|---:|---:|---:|
| Training | 650, from prepared `raw/` | 650 | 651 | 650 | 2,882 |
| Validation | 150 | 150 | 151 | 150 | 655 |
| Testing | 200 | 200 | 201 | 200 | 864 |

Annotation component counts are recorded in `reports/data_readiness_gate/dataset_inventory.json`; physical source totals were checked for this document. Bone-level file counts include an extra JSON per partition and must not be described as additional annotated images. Tooth masks are nested in per-image directories and must be counted recursively.

Annotation meanings:

- `Masks (Tooth-wise)`: individual tooth-region masks, used by instance segmentation.
- `Masks (Radiograph-wise)`: image-level tooth-region masks, used by semantic segmentation.
- `Bone Level Annotations`: image-level bone-line coordinates; training code rasterizes lines into targets.
- `Key Points Annotations`: CEJ and apex/keypoint coordinates.
- `Characteristics of radiographs included.xlsx`: supplementary source spreadsheet; its contents were not parsed in this inventory.

These are structural targets. They are not expert-confirmed periodontal lesion masks, disease presence, severity, stage, treatment or progression labels. Associating a bone line or landmark with a particular tooth/surface needs its own validated correspondence.

The remediation-v2 summary reports **645 training, 147 validation and 198 historical testing records**, with 10 exclusions and no remaining quarantined images. The relevant files are `denpar_clean_train_manifest.json`, `denpar_clean_validation_manifest.json`, `denpar_clean_historical_test_manifest.json`, and the accompanying exclusion, duplicate-group and integrity files. See [the remediation summary](../artifacts/denpar-leakage-remediation-v2/summary.md).

Historical Testing has already been exposed and is not a pristine final evaluation set. Passing duplicate checks does not establish patient independence. Merely having remediation manifests on disk does not mean every historical training script enforces them; inspect the chosen loader and run configuration.

## 4. Perio-KPT: landmark supervision

Canonical location: `datasets/sources/perio_kpt/extracted/Periodontal_Keypoint_Dataset/`. The sibling `original/` directory is currently empty. The extracted tree contains **1,961 PNG files and 1,961 TXT files**, including repeated fold and representation copies.

| Subdirectory | Meaning |
|---|---|
| `0_Baseline/` | Baseline image/label representation; mixes detection and pose rows and is excluded by the project landmark protocol |
| `1_Experiment/standard_box/` | Five supplied folds used by the landmark pipeline |
| `1_Experiment/rotating_box/` | Alternative representation, not the selected training input |
| `1_Experiment/holdout_test_standard_box/` | Separate 18-image holdout |

Each supplied fold contains 140 training and 35 validation radiographs. These are repeated partitions of the same 175 development radiographs, not 875 independent images. The existing EDA reports 696 objects per complete fold and 78 parsed objects in the holdout, with one malformed holdout row.

A standard pose row has **38 values**: object class, normalized box center/width/height, and eleven `(x, y, visibility)` triplets. Object classes are single-root, double-root, triple-root, ARR region and PLS region. The fixed keypoint channel order is:

`CEJ-m, BL-m, RL-m, CEJ-d, BL-d, RL-d, RL-c, FA, FBL-m, FBL-d, ARR`

Here CEJ denotes the cementoenamel junction, BL bone level, RL a root landmark; m/d designate mesial/distal and c the central root landmark. Other abbreviations remain the source schema's channel names; consult the schema rather than inventing clinical meanings.

Visibility 0 is unavailable/not applicable and is masked out of heatmap loss. Visibility 1 and 2 remain annotated points and should be reported separately. The protocol records exclusions for a malformed 41-value holdout row and an out-of-bounds object box; source files remain unchanged. A row count is not necessarily the number of usable training crops.

Prepared fold evidence: `artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json`. Loader and channel definitions: `backend/app/perio_kpt_landmarks/training_data.py` and `schema.py`.

When required landmarks are available, the project derives:

`RBL% = 100 × distance(CEJ, bone level) / distance(CEJ, selected root landmark)`

This is a radiographic geometric measurement. Missing/invalid landmarks produce an unassessable result; it is not clinical attachment loss, probing depth or a diagnosis. Patient identifiers are unavailable. See [the protocol](perio_kpt_stage2_protocol.md) and [the existing EDA](../reports/perio_kpt_eda/report.md). The protocol contains historical Gate-1 wording that the training module was absent; the training modules now exist and are listed below.

## 5. Gingivitis: intraoral images, region labels and captions

Source root: `datasets/sources/gingivitis_image_captioning/A DENTAL INTRAORAL IMAGE DATASET OF GINGIVITIS FOR IMAGE CAPTIONING/`.

The extracted source is under `Dataset/Dataset/`, alongside `Dataset.rar`. It contains 732 Training, 182 Validation and 182 Test JPGs, with 1,096 TXT annotation files overall. Caption CSVs have 2,196 Training, 546 Validation and 546 Test data rows. Their fields include `FileName`, `#`, and `BS1`; the Validation CSV also contains a non-ASCII field. Caption rows are not image counts, and their clinical meaning was not revalidated here.

Prepared model input: `datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset/`.

Frozen split: `artifacts/gingivitis-image-level-split-v2/split_manifest.csv`.

| Split | Cleaned images | MGI boxes | MGI0 | MGI1 | MGI2 | MGI3 | MGI4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 707 | 8,484 | 232 | 1,201 | 2,112 | 3,254 | 1,685 |
| Validation | 180 | 2,160 | 29 | 304 | 770 | 747 | 310 |
| Test | 174 | 2,088 | 33 | 290 | 875 | 689 | 201 |
| Total | 1,061 | 12,732 | 294 | 1,795 | 3,757 | 4,690 | 2,196 |

Image counts were checked on disk. Box counts and class distribution come from [the 2026-10-24 EDA](../reports/gingivitis_eda_report.md) and `artifacts/gingivitis-ordinal-audit/audit_report.json`.

YOLO labels encode class and normalized box geometry. Source classes 2–6 map to MGI0–MGI4 in the project. Every retained image had 12 MGI boxes in that audit. This does not supply stable tooth identities or a validated 12-tooth numbering scheme. MGI0 is especially rare: 294/12,732 boxes (2.31%).

The parent `gingivitis_clean_v1/` also retains an uncleaned `Dataset/` copy containing 1,096 images. Thus its 2,157 JPG files represent 1,096 retained originals plus 1,061 cleaned files, not 2,157 independent samples.

The frozen split report records no retained cross-split exact-file/pixel duplicates and no unresolved near-duplicate candidates. Patient independence remains unverified. Image ordering is associated with MGI distributions and must not be treated as progression. The selected two-stage code learns class-agnostic regions and then crop-level ordinal grades; captions are not its training target. Keep the frozen Test split out of model selection.

## 6. BRAR: panoramic images and metadata

Location: `datasets/sources/brar/BRAR-anchored multimodal dataset/`.

There are **988 JPG images and 988 metadata rows**. The source root also retains the ZIP, `BRAR_annotation_protocol_v1.0.pdf` and `BRAR_codebook_v1.0.xlsx`.

`meta_data.csv` fields are `Age`, `Bone resorption`, `Bone resorption Age`, `File name`, `Functional tooth logarithm`, `Gender`, `Implant`, `Level`, `Number of missing teeth`, and `Residual root`.

The stored audit reports Level 1: 170, Level 2: 560 and Level 3: 258. Prepared audit and split files are in `datasets/prepared/project_dataset/brar/`; the documented seeded split is 690 training, 149 validation and 149 testing records.

The target is the dataset's panoramic bone-resorption grade. The multimodal experiment permits age, gender, missing teeth, implants, residual roots and functional tooth information. It excludes `Bone resorption` and `Bone resorption Age` from predictors because they directly encode the target's derivation. These metadata do not establish image-paired CAL, probing depth or longitudinal outcomes. See [the BRAR experiment documentation](brar_experiment.md).

## 7. Additional local datasets

### Periapical lesions

`datasets/sources/periapical_lesions/` contains 150 JPGs in each of `1. Rx Canon`, `2. Rx iPhone` and `3. Rx Xiaomi`, plus `periapical_lesions_classification.xlsx`. These are device-grouped files, not demonstrated independent patients. The spreadsheet's label vocabulary, pairing and class distribution were not parsed in this inventory. No specific integrated training entry point was established for this collection.

### NHANES tables

`datasets/sources/nhanes_periodontitis/Periodontitis/Periodontitis/` contains 25 SAS transport (`.xpt`) tables. The parent root retains `Periodontitis.zip`.

Table stems: `ALB_CR_F`, `ALQ_F`, `ARX_F`, `BIOPRO_F`, `BMX_F`, `BPX_F`, `CBC_F`, `CRP_F`, `DEMO_F`, `DPQ_F`, `DXXFEM_F`, `GHB_F`, `HDL_F`, `INQ_F`, `OCQ_F`, `OGTT_F`, `OHXDEN_F`, `OHXPER_F`, `OSQ_F`, `PAQ_F`, `SLQ_F`, `SMQRTU_F`, `SMQ_F`, `TCHOL_F`, `TRIGLY_F`.

This inventory verifies table presence, not individual variables, row counts, survey weights or linkage rules. There is no verified pairing with this project's dental images. These files therefore do not fill the missing image-paired clinical-reference fields automatically.

### Thesis collection

Root: `datasets/sources/thesis_collection/DATASETS THESIS/`.

| Subcollection | Inspected contents |
|---|---|
| `hugging datasets/` | 3,673 JPGs, COCO-style annotation JSON, annotation ZIP and auxiliary files. JSON lists 3,000 training images/4,665 annotations and 673 validation images/997 annotations. The single category is `Apical Periodontitis`. |
| `zenodo datasets/` | `panoramic_radiography_yolo_dataset_14_classes/`, its ZIP, and train/valid/test/test_alte_cabinete directories; 1,807 JPGs, one PNG and 1,810 TXT files across the subcollection. The 14-class vocabulary was not verified here. |
| `medeley datasets/` | Three RAR archives under the panoramic-periapical-lesion collection; archive members were not expanded for this inventory. |

Apical periodontitis is the supplied COCO category name; it must not be silently equated with the thesis's localized marginal periodontal-disease target. Cross-source overlap and label compatibility remain unverified.

### MIO collection

This collection is currently at repository-root `MIO Dataset/` and is absent from the older dataset catalog.

| Folder | Image files |
|---|---:|
| `GINGIVITIS/GINGIVITIS/` | 313 JPG |
| `PERIODONTITIS (1)/PERIODONTITIS/` | 227 JPG |
| `SANO/SANO/` | 218 JPG + 7 PNG |
| Total | 765 |

There is also one `.ini` file in the gingivitis tree. These are directory names, not independently validated expert diagnoses. Source provenance, clinical definitions, duplicates, patient grouping, localization annotations and a frozen split remain **UNVERIFIED** in this inventory. No dedicated MIO training pipeline was established by this inspection.

## 8. Prepared data and review records

Under `datasets/prepared/project_dataset/`:

| Directory | Current contents and interpretation |
|---|---|
| `raw/` | 650 JPG radiographs used as DenPAR training sources |
| `cleaned/` | 650 JPG outputs plus an auxiliary file |
| `processed/` | 650 primary PNGs and 650 comparison PNGs under `comparisons/`, plus JSON metadata/auxiliary files; comparisons are not extra samples |
| `annotations/` | Two JSON files; presence does not establish complete expert disease labels |
| `manifests/` | One CSV and three JSON files describing prepared records/splits |
| `brar/` | BRAR audit JSON and split CSV |
| `gingivitis_clean_v1/` | Retained source copy, cleaned copy and cleaning reports/manifests |
| `structural_prepared/` | 150 JPGs, 808 PNGs, three JSON files and one CSV; generated structural assets, not an independent source cohort |
| `analysis_reports/`, `reports/` | Dataset summaries and generated figures |
| `train/`, `validation/`, `test/` | Currently empty; do not infer usable training partitions from directory names |

`structural_analysis/` also holds correspondence outputs and trainable/unresolved structural manifests. Their targets remain structural, even where the filename includes “ground truth.”

The current `datasets/review/` inventory contains 25 JSON files in `expert_corrections_v1/`, one JSON in `guided_validation/`, and 83 JSON plus 18 image files in `review_data/`. These are file counts, not approved-case counts. Review files may encode revisions, sessions, configuration or multiple records per image. No reviewer identifiers or case contents are reproduced here.

The saved readiness audit reports 650 project-local images and zero expert-validated disease labels at its audit time. Newer review files exist, so this document does **not** claim that the saved audit proves the current approved-label count. A fresh review-state/provenance audit is needed before making that claim.

## 9. Exact locations of model training code

The table identifies executable training sources and their roles. A script's existence does not prove a completed run or that its defaults match the latest split policy.

| Model/task | Training code | Inputs / role |
|---|---|---|
| DenPAR tooth-instance Mask R-CNN | [backend/app/tooth_instance_baseline/train.py](../backend/app/tooth_instance_baseline/train.py) | Tooth-wise masks and radiographs; independent tooth boxes/masks |
| U-Net tooth-region localizer | [backend/train_tooth_localizer.py](../backend/train_tooth_localizer.py) | Radiograph-wise tooth masks; semantic regions rather than distinct instances |
| DenPAR bone-line baseline V1 | [backend/train_bone_lines.py](../backend/train_bone_lines.py) | Small U-Net and rasterized bone-line targets |
| Bone-line V2 pilot | [backend/train_bone_lines_v2.py](../backend/train_bone_lines_v2.py) | Letterboxed low-resource bone-line experiment |
| Bone-line V3 experiment | [backend/train_bone_lines_v3.py](../backend/train_bone_lines_v3.py) | 384-pixel ResNet-18 U-Net bone-line experiment |
| DenPAR CEJ/apex heatmaps | [backend/train_denpar_landmarks.py](../backend/train_denpar_landmarks.py) | Image-level keypoint heatmap baseline |
| Perio-KPT landmark smoke training | [backend/app/perio_kpt_landmarks/train.py](../backend/app/perio_kpt_landmarks/train.py) | One-epoch smoke entry point; currently accepts `--mode smoke` |
| Perio-KPT controlled landmark pilot | [backend/app/perio_kpt_landmarks/pilot.py](../backend/app/perio_kpt_landmarks/pilot.py) | Controlled fold-0 landmark training |
| Perio-KPT class-aware V2 pilot | [backend/app/perio_kpt_landmarks/v2_pilot.py](../backend/app/perio_kpt_landmarks/v2_pilot.py) | Class-aware landmark experiment |
| Perio-KPT direct RBL smoke | [backend/app/perio_kpt_landmarks/train_rbl.py](../backend/app/perio_kpt_landmarks/train_rbl.py) | One-epoch direct RBL regression check |
| Perio-KPT direct RBL pilot | [backend/app/perio_kpt_landmarks/rbl_pilot.py](../backend/app/perio_kpt_landmarks/rbl_pilot.py) | Fold-0 RBL regression and uncertainty calibration |
| Gingivitis region/class baseline | [backend/app/gingivitis_detection/train.py](../backend/app/gingivitis_detection/train.py) | Earlier gingivitis detection training |
| Gingivitis two-stage pilot | [backend/app/gingivitis_detection/two_stage_pilot.py](../backend/app/gingivitis_detection/two_stage_pilot.py) | Class-agnostic Faster R-CNN followed by ResNet-18 dual-head ordinal classifier; includes optional classifier-balanced sampling |
| BRAR image and multimodal models | [backend/app/brar_experiment/train.py](../backend/app/brar_experiment/train.py) | `--mode image` and `--mode multimodal` experiments |
| Expert-label disease-presence baseline | [backend/ml/train.py](../backend/ml/train.py) | ResNet-18; refuses training without required expert-validated binary labels and manifest checks |
| Expert-label severity baseline | [backend/ml/severity/train.py](../backend/ml/severity/train.py) | Separate severity training with label/sample requirements; not interchangeable with BRAR or MGI grades |

Additional experimental/debug training helpers live in `backend/app/perio_kpt_landmarks/`: `tiny_overfit.py`, `v21_tiny_overfit.py`, `auxiliary_tiny_overfit.py`, `v2_smoke.py`, `structured_decoder_experiment.py` and `root_failure_ablation.py`. Gingivitis also has `two_stage_smoke.py`. Treat these as isolated experiments/checks, not the default production training recipe.

### Supporting code and saved outputs

| Family | Architecture / data code | Output locations to inspect |
|---|---|---|
| Tooth instances | `backend/app/tooth_instance_baseline/model.py`, `data.py` | `models/`, `artifacts/denpar-pseudolabel/`; exact destination is run-config dependent |
| Perio-KPT | `model.py`, `model_v2.py`, `model_v21.py`, `training_data.py`, `geometry.py`, `rbl_regression.py` in its module | `artifacts/perio-kpt-landmarks/` |
| Gingivitis | `model.py`, `dataset.py`, `two_stage.py`, `ordinal.py` in its module | `artifacts/gingivitis-detection/`; additional local pilot outputs exist under `backend/artifacts/gingivitis-detection/` |
| BRAR | `backend/app/brar_experiment/prepare.py`, `train.py`, `validate.py` | `models/brar_image/`, `models/brar_multimodal/`, `models/brar_validation/` |
| Generic classifiers | `backend/ml/models/classifier.py`, `backend/ml/training/engine.py` | Destination depends on training configuration; severity artifacts also exist under `backend/ml/checkpoints/severity/` |

The audit-oriented notebook is [notebooks/periodontal_model_training_and_evaluation.ipynb](../notebooks/periodontal_model_training_and_evaluation.ipynb). It documents training/evaluation provenance and defaults to read-only behavior; it is not a replacement for the original training modules. See [its README](../notebooks/README.md).

Most `app.*` and `ml.*` module commands are run from `backend/` with `.venv/Scripts/python.exe`. Inspect the entry point's argument parser, dataset loader and saved run configuration before launching it. Some legacy scripts use old aliases or official split defaults; some smoke scripts intentionally cannot perform full training. No training command was executed while creating this document.

## 10. What the available evidence does and does not support

The inspected files support separate experiments in tooth segmentation, bone-line prediction, landmark prediction, derived RBL geometry, MGI classification and BRAR grade classification. Their labels must remain separate.

The following are not established by this inventory:

- A unified expert-validated localized periodontal-disease training set.
- Verified image-paired CAL, probing depth, bleeding-on-probing and other clinical reference measurements.
- Patient-independent splits across all datasets.
- Paired longitudinal visits establishing disease progression.
- Validated treatment recommendations, clinical staging or external clinical generalization.
- Licenses or redistribution permissions for every retained source.

Counts above distinguish direct filesystem inspection from existing audit summaries. This was a documentation inventory, not a new image-decoding, duplicate-hash, clinical-annotation or checkpoint-reproduction audit. Unparsed spreadsheet/archive/table schemas remain explicitly unverified. Source reports and manifests should accompany any thesis claim that relies on their numbers.
