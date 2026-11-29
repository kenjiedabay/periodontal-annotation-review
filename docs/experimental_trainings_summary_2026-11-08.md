# Experimental Model Trainings Conducted in the Study

**Evidence cut-off:** 8 November 2026
**Purpose:** To explain the model-training experiments completed in the periodontal annotation and review project, the reason for each experiment, the evidence produced, and the limits of the resulting claims.

## 1. Overview

This project did not train one model to perform every periodontal task. Separate models were trained because the datasets contain different forms of ground truth:

- DenPAR provides radiographs, tooth masks, bone-line annotations, and image-level CEJ/apex points.
- Perio-KPT provides tooth/root classes and tooth-level anatomical landmarks.
- The gingivitis dataset provides intraoral-photo gingival regions with Modified Gingival Index (MGI) grades.
- BRAR provides whole-panoramic bone-resorption severity levels.

These targets are not interchangeable. Tooth segmentation and landmark localization are structural tasks, MGI is an ordinal gingival-inflammation label, and BRAR is an image-level panoramic severity label. None of the experiments alone establishes a clinical diagnosis, periodontal stage or grade, treatment recommendation, or disease progression.

The experiments followed a staged procedure wherever possible: verify the data and split manifest, run a smoke test, train on the development data, select a checkpoint using Validation only, and preserve the designated Test or final holdout. A smoke run was used only to verify that the code, data loader, loss, checkpoint writing, and GPU path worked; its metrics were not treated as performance results.

## 2. Summary of the completed training studies

| Study | Main model | Evaluation status | Main finding | Decision |
| --- | --- | --- | --- | --- |
| DenPAR tooth instances | Mask R-CNN ResNet-50-FPN | Validation and historically exposed Test | Validation Dice 0.9448; Test Dice 0.9400 | Retained as the structural tooth-mask model |
| DenPAR bone line | ResNet-18 U-Net-style model, 384 px | Validation only for v3 development | Paired Validation F1 0.8472 under the standardized comparison | Retained as the strongest bone-line checkpoint; expert review still pending |
| DenPAR whole-image CEJ/apex retrain | Two-channel heatmap model, 256 px | Frozen Validation only | CEJ F1 0.5772; apex F1 0.3880; S3 MAE 14.72 percentage points | Exploratory result only |
| DenPAR top-down CEJ/apex | Per-tooth crop heatmap model | Frozen Validation only | CEJ F1 0.542; apex F1 0.277; S3 MAE 20.47 points | Did not improve in this pilot; predicted-mask condition stopped |
| Perio-KPT landmarks | ResNet-18 encoder with heatmap decoder | Five-fold, three-seed development CV | Root-normalized NME 0.2305; RBL MAE 20.91 points | Not ready for final holdout or clinical use |
| Perio-KPT root-endpoint weighting | Same model with RL-m/RL-d weight 2.0 | Fold-0 Validation pilot | Worse landmark and band metrics than the matched control | Rejected; no five-fold expansion |
| Perio-KPT direct RBL | Tooth-crop regression model | Fold-0 Validation pilot | Oracle-box MAE 5.98 points, but usable uncertainty coverage was about 1% | Research branch only; not frontend-ready |
| Gingivitis MGI | Two-stage detector and crop classifier | Frozen Validation only | Localization coverage 0.977; connected macro-F1 remained 0.303 for the selected balanced ResNet run | Grading, especially MGI0, remains the bottleneck |
| BRAR severity | Ordinal fine-tuned ResNet-18 | Five-fold development CV and historically re-exposed holdout | CV macro-F1 about 0.59; holdout macro-F1 0.582 | Frozen whole-image severity result |

## 3. DenPAR structural-model training

### 3.1 Tooth-instance segmentation

The DenPAR tooth-instance baseline was trained to identify and segment each visible tooth independently. A Mask R-CNN with a ResNet-50 Feature Pyramid Network backbone was initialized with COCO-pretrained weights and then fully fine-tuned. Images were converted to grayscale, contrast-normalized with CLAHE, resized without changing their aspect ratio, and placed on a 1024 x 1024 canvas. Masks used nearest-neighbour resizing.

The official partitions contained 650 Training images with 2,882 tooth instances, 150 Validation images with 655 instances, and 200 Testing images with 864 instances. Training used a maximum of 10 epochs, batch size 1, seed 42, automatic mixed precision, and Validation Dice for checkpoint selection. Epoch 8 was selected.

The selected checkpoint obtained Validation Dice 0.944827 and IoU 0.897386. The already-performed Test evaluation reported Dice 0.940002, IoU 0.890467, precision 0.924804, and recall 0.960298. The formal model lock was created after the first Test exposure, so the Test result is historical rather than a pristine prospective final evaluation. Patient identifiers were unavailable, and patient independence is therefore **UNVERIFIED**.

This experiment supports tooth-mask generation and crop preparation. It does not detect periodontal lesions or assign disease severity.

Primary evidence: [final model report](../models/tooth_instance_maskrcnn_baseline/full_run/reports/final_model_report.md), [model lock](../models/tooth_instance_maskrcnn_baseline/full_run/reports/final_model_lock.json), and [Test report](../models/tooth_instance_maskrcnn_baseline/full_run/reports/test_report.json).

### 3.2 Bone-line localization

The earliest bone-line experiments used a small U-Net at 128 and 256 pixels. The 256-pixel version produced a modest improvement over the 128-pixel baseline but also produced broad false-positive regions, showing that a tolerant pixel F1 alone was insufficient evidence of accurate anatomical measurement.

The later v3 experiment used a pretrained ResNet-18 encoder with a U-Net-style decoder at 384 x 384 pixels. It used letterboxed images, CLAHE preprocessing, focal/Tversky-style loss, mixed precision, seed 42, and validation threshold selection. The run stopped after four epochs; epoch 2 was best. In the later paired 147-image Validation comparison using the same tolerance definition, v3 achieved precision 0.8521, recall 0.8706, F1 0.8472, and normalized symmetric distance 0.0148. The corresponding v2 values were F1 0.6319 and symmetric distance 0.0358.

The v3 checkpoint was therefore retained as the stronger structural line localizer. This result remains Validation-only, and expert review was still pending. A fixed post-processing experiment on 8 November removed small components and skeletonized the line mask. It reduced F1 from 0.867 to 0.834 under that experiment's fixed protocol, so the candidate was rejected and no checkpoint was replaced.

Primary evidence: [v2-v3 comparison](../artifacts/denpar-bone-line/v2_v3_comparison_final/report.json), [v3 pilot report](../models/bone_line_resnet18_unet_384_v3_tol9/pilot_report.json), and [post-processing experiment](../reports/bone_line_postprocess_experiment_2026-11-08.md).

### 3.3 Whole-image CEJ and apex localization

The first balanced CEJ/apex heatmap model was trained on 649 Training radiographs and selected on 150 Validation radiographs. It predicted one CEJ heatmap and one apex heatmap at 256 pixels. Its original 12-epoch run reached only 0.321 CEJ F1 and 0.083 apex F1 at the recorded eight-pixel matching radius, which was too weak for dependable derived measurement.

An exploratory retrain was then pre-registered and run on 8 November. It used the existing 256-pixel whole-image architecture, a fixed seed of 42, a passing one-epoch smoke gate, and a 30-epoch pilot budget. Training used only the supplied Training partition, checkpoint selection used Validation, and Testing was not read. The best legacy heatmap macro-F1 occurred at epoch 29.

The frozen-ID evaluator covered 147 Validation radiographs and 312 complete ground-truth teeth, using oracle tooth masks and the existing bone-line v3 checkpoint. It reported CEJ F1 0.5772, apex F1 0.3880, and S3 annotation-derived geometric MAE 14.72 percentage points with a 95% image-cluster bootstrap interval of 12.77 to 16.76. Coverage was 87.8% or 548 sites.

This was an exploratory, Validation-selected result without a paired interval against the earlier checkpoint. The source points are not natively linked to tooth masks; therefore, the evaluation uses geometric correspondence and does not establish expert-confirmed tooth-level RBL.

Primary evidence: [experimental retrain report](../reports/denpar_landmark_experimental_retrain_2026-11-08.md).

### 3.4 Top-down per-tooth landmark experiment

The top-down experiment tested whether landmark prediction would improve when the model received one padded tooth crop instead of a complete radiograph. Oracle tooth masks generated the crops. Because DenPAR does not provide a stable identifier linking each point to a mask, training labels used the existing nearest-mask geometric rule. This is a proxy correspondence, not an expert-confirmed tooth/landmark pairing.

After a successful smoke run, the seed-42 pilot trained for 30 epochs using 2,642 Training crops and 600 Validation crops. On the same frozen 147-image Validation list, the oracle-crop model obtained CEJ F1 0.542, apex F1 0.277, and S3 geometric MAE 20.47 percentage points with a 95% interval of 17.44 to 23.75. Coverage was 56.7%.

Even with favourable oracle crops, the top-down candidate did not improve over the whole-image exploratory checkpoint. The planned predicted-Mask-RCNN crop condition was therefore not run.

Primary evidence: [top-down experiment report](../reports/denpar_topdown_landmark_experiment_2026-11-08.md).

## 4. Perio-KPT landmark and RBL training

### 4.1 Baseline landmark model and full cross-validation

The Perio-KPT model predicts anatomical landmarks from tooth-level crops. Its principal architecture uses a ResNet-18 encoder and an 11-channel U-Net-style heatmap decoder. Unavailable landmarks are masked out of the loss. The supplied five-fold structure was retained: each fold contains 140 Training and 35 Validation radiographs from the 175-image development set. A separate 18-image final holdout was protected.

The main v1 study used five folds and seeds 42, 43, and 44, for 15 completed runs. Each run allowed up to 50 epochs with patience 10, AdamW learning rate 0.0003, batch size 4, mixed precision, Validation root-normalized mean error for selection, and thermal safeguards. The manifest audit found no development/holdout overlap, but it found one exact duplicate image pair crossing train and Validation in folds 2 and 4. Patient independence remains **UNVERIFIED**, and the study must not be described as leakage-free.

Across the 15 Validation runs, root-normalized mean error was 0.2305 +/- 0.0129, PCK@0.10 was 0.5129 +/- 0.0234, RBL MAE was 20.91 +/- 1.94 percentage points, and RBL bias was +16.88 +/- 2.47 points. Band macro-F1 was 0.4152 and quadratic weighted kappa was 0.1928. Excluding the known duplicate pair barely changed NME or RBL MAE.

The model was also compared with a fold-local constant-median RBL baseline. The learned Euclidean landmark pipeline had about 20.9-point MAE, while the constant baseline had about 8.9-point MAE. A three-seed landmark ensemble reduced RBL MAE to about 16.0 points but remained worse than the constant baseline. The saved checkpoints therefore did not justify final-holdout scoring.

An axial-projection calculation reduced the apparent error, but it changes the repository's original Euclidean measurement definition. It remains an experimental measurement analysis and is not a validated replacement metric.

Primary evidence: [CV summary](../artifacts/perio-kpt-landmarks/cv/v1-5fold-3seed-2026-10-31/cv_summary.json), [diagnostics](../artifacts/perio-kpt-landmarks/cv/v1-5fold-3seed-2026-10-31/diagnostics.json), and [fold audit](../artifacts/perio-kpt-landmarks/audit/fold_audit_2026-10-31.json).

### 4.2 Geometry and landmark-weighting pilots

Several controlled pilots tested whether anatomical constraints or additional emphasis on root endpoints could improve the baseline.

The target-guided geometry-loss pilot passed its small-data fitting checks but did not improve fold-0 Validation. Compared with its matched baseline, mean landmark error increased from 35.69 to 41.15 pixels, PCK@0.05 decreased from 48.65% to 42.67%, and mesial/distal RBL MAE increased from 30.95/30.85 to 49.02/37.61 points. It was not expanded to five-fold training.

The later RL-m/RL-d weight-2.0 pilot was compared with a matched 256-pixel control. Root NME worsened from 0.2331 to 0.2510, PCK@0.10 decreased from 51.22% to 45.21%, RBL MAE changed from 19.04 to 19.34 points, and band macro-F1 decreased from 0.433 to 0.326. The correct conclusion is that endpoint upweighting **did not improve in this pilot**.

Primary evidence: [geometry pilot](../artifacts/perio-kpt-landmarks/gate5/pilot_fold0_geometry_target_v3/pilot_report.json), [matched control](../artifacts/perio-kpt-landmarks/cv/v1-256-fp32-batch2-fold0-development-control-rerun-2026-11-05/fold0_seed42/result.json), and [endpoint-weighting pilot](../artifacts/perio-kpt-landmarks/cv/v1-256-root-endpoint-weight2-fold0-pilot-2026-11-05/fold0_seed42/result.json).

### 4.3 Direct RBL regression pilot

A separate tooth-crop regressor directly predicted mesial and distal annotation-derived RBL percentages. The fold-0 pilot initialized its encoder from the earlier landmark model and selected epoch 5. With ground-truth crop boxes, overall Validation MAE was 5.98 percentage points. With connected predicted tooth boxes, mesial and distal MAE were 5.44 and 6.79 points.

However, the uncertainty gate accepted only about 1% to 2% of surfaces, root class remained unknown in the connected path, and the study used only one development fold. The model was therefore not released as a validated screening or measurement system. Direct regression and landmark-derived RBL are different experimental branches and must not be reported as interchangeable evidence.

Primary evidence: [direct-RBL pilot](../artifacts/perio-kpt-landmarks/gate4/rbl_regression_pilot_fold0_v1/pilot_report.json) and [connected evaluation](../artifacts/perio-kpt-landmarks/gate4/rbl_regression_pilot_fold0_v1/connected_evaluation/report.json).

## 5. Gingivitis MGI training

The gingivitis study used a two-stage design. First, a detector localized gingival regions. Second, a crop classifier assigned one of five MGI grades. This separated localization quality from ordinal grading quality and made it possible to identify which stage limited performance.

The selected balanced ResNet seed-42 pilot used two detector epochs and up to nine classifier epochs, selecting classifier epoch 5 on Validation. Detector region recall was 0.9773. The crop classifier achieved Validation accuracy 0.4227, macro-F1 0.3338, and grade MAE 0.6884. In the connected end-to-end evaluation, 2,111 regions were matched, localization coverage was 0.9773, macro-F1 was 0.3026, and matched grade MAE was 0.6627. MGI0 recall was only 0.069 in crop classification and zero in the connected class-specific evaluation.

An EfficientNet-B0 crop-classifier pilot achieved crop macro-F1 0.3391 but connected macro-F1 only 0.2365 and matched grade MAE 0.9119. It did not pass the promotion rule. The evidence therefore indicates that grading and crop classification, especially the rare MGI0 class, are the primary bottlenecks rather than basic region localization.

All cited runs used Validation only; the Test split was not used for training selection or pilot comparison. The MGI output describes visible gingival inflammation in intraoral photographs and is not a radiographic periodontal diagnosis.

Primary evidence: [balanced ResNet pilot](../artifacts/gingivitis-detection/two-stage-v5-balanced-resnet-s42-20261106-01/pilot_report.json), [EfficientNet pilot](../artifacts/gingivitis-detection/two-stage-v5-efficientnet-pilot-20261103/pilot_report.json), and [connected error audit](../artifacts/gingivitis-detection/two-stage-v5-connected-validation-audit-20261106-01/audit_report.json).

## 6. BRAR panoramic severity training

BRAR was treated as a separate whole-image severity study. It contains 988 complete panoramic image/metadata pairs labeled as Levels 1, 2, and 3. The frozen split contains 690 Training, 149 Validation, and 149 Testing records. Patient identifiers are unavailable, so patient independence is **UNVERIFIED**.

The first seed-42 experiments compared an image-only fine-tuned ResNet-18 with a model that also used safe metadata. The image-only model achieved Test accuracy 0.564, macro-F1 0.511, and ordinal MAE 0.483. Adding age and dental-status metadata did not improve macro-F1, although ordinal MAE was slightly lower. The image-only model was retained as the primary baseline.

The later development study used five-fold out-of-fold predictions across the combined 839 Training and Validation images. The fine-tuned ordinal ResNet-18 obtained macro-F1 0.5897. A fixed-embedding RBF SVM obtained 0.5098 and XGBoost obtained 0.4872. Paired bootstrap intervals supported only the conclusion that the fine-tuned ResNet-18 outperformed these fixed-embedding baselines.

EfficientNet-B0 reached development macro-F1 0.6233 versus approximately 0.5900 for ResNet-18, but the paired difference interval crossed zero. EfficientNet was therefore not established as the winner and did not receive the holdout. A DenseNet-121 one-epoch feasibility run was not treated as a substantive comparison.

The frozen ordinal ResNet-18 was evaluated on the 149-image historically re-exposed holdout. It obtained macro-F1 0.5817 with a 95% image-bootstrap interval of 0.4929 to 0.6643, QWK 0.5112 with an interval of 0.3916 to 0.6280, and ordinal MAE 0.4161. The result is described as **compatible with** the development CV under wide intervals, not as independent external validation. No post-holdout tuning is permitted.

Grad-CAM was generated for nine preselected correctly classified Validation images. These maps are qualitative attention evidence only and were not assessed by a dental expert.

Primary evidence: [frozen BRAR report](../reports/brar_modelling_frozen_2026-11-06.md), [classical comparison](../artifacts/brar-classical-development-2026-11-03/results.json), and [holdout evaluation](../artifacts/brar-holdout-eval-2026-11-06/evaluation_report.json).

## 7. Representative result images and their interpretation

The following images are examples from saved experiment artifacts. They illustrate model outputs, but a small number of selected examples cannot replace aggregate evaluation.

### 7.1 DenPAR tooth-instance segmentation

![Mask R-CNN tooth-instance segmentation example](../models/tooth_instance_maskrcnn_baseline/full_run/qualitative_predictions/1.png)

*The filled regions show predicted and reference tooth masks over a periapical radiograph. The close boundary agreement is consistent with the strong aggregate Dice score. This image demonstrates tooth segmentation only; it does not identify periodontal disease or bone loss.*

### 7.2 DenPAR bone-line localization

![DenPAR bone-line localization review example](../artifacts/denpar-bone-line/v2_v3_comparison_final/dentist_review/reviewer_bundle/BL-01.png)

*The orange marks are a saved bone-line model output prepared for blinded dentist review. The fragmented response illustrates why pixel-level F1 and distance measures must be accompanied by anatomical review. The image does not establish a tooth-specific clinical bone-loss percentage.*

### 7.3 DenPAR CEJ/apex landmark experiment

![DenPAR whole-image landmark evaluation overlay](../artifacts/denpar-landmark-experimental-retrain-2026-11-08/validation-eval/overlays/Validation_1148.png)

*This Validation overlay combines tooth-mask outlines, landmark references or predictions, and the bone-line output. Several predicted points occur outside plausible tooth anatomy. It visually explains why the exploratory aggregate result cannot yet be treated as validated automatic RBL measurement.*

### 7.4 Perio-KPT tooth-level landmarks

![Perio-KPT typical landmark error example](../artifacts/perio-kpt-landmarks/cv/v1-256-fp32-batch2-fold0-development-control-rerun-2026-11-05/fold0_seed42/error_analysis/examples/typical_1_Image174_object-2.png)

*Green circles and red crosses show the paired landmark locations in a typical fold-0 error-analysis crop. The displayed mean error is 25.9 pixels. A visually plausible crop can still contain errors large enough to destabilize a ratio such as RBL.*

### 7.5 Gingivitis region detection and MGI grading

![Gingivitis Validation overlay](../artifacts/gingivitis-detection/augmentation-v4-pilot15-20261013-01/validation_analysis_v1/overlays/typical_00779_f1_0.417.jpg)

*Red and green boxes compare predicted and reference gingival regions and grades in an earlier Validation pilot. Many regions are spatially close while their MGI labels disagree. This supports the later connected audit's conclusion that grading is a larger bottleneck than basic localization.*

### 7.6 BRAR Grad-CAM

![BRAR Level 2 Grad-CAM example](../artifacts/brar-gradcam-final-2026-11-06/level2_patient_image_000124_33072be7.png)

*The left panel is the panoramic input and the right panel is a Grad-CAM attention overlay from a correctly classified Validation image. Attention is broad and includes restorative and posterior regions. Because these maps were preselected and not assessed by a dental expert, they are qualitative explanation only, not lesion localization.*

## 8. Complete model-experiment inventory

The main narrative above explains the experiments that produced the strongest or decision-changing evidence. The table below completes the inventory at the **experiment-family level**. Repeated smoke runs, interrupted retries, checkpoint-reload checks, and threshold-only analyses are grouped with their parent experiment because they are not independent trained-model comparisons.

| Dataset/task | Experiment family or variant | Execution/evidence status | How it is represented in this document |
| --- | --- | --- | --- |
| Expert-labelled periodontal disease | Binary ResNet-18 classifier | **BLOCKED**: no eligible expert-validated binary manifest | Listed as blocked; no performance claimed |
| Expert-labelled periodontal severity | General multiclass ResNet-18 severity classifier | **BLOCKED**: insufficient eligible expert-validated classes/samples | Listed as blocked; separate from BRAR and MGI |
| MIO whole-image classes | Proposed ResNet-18/EfficientNet-B0 classifier | **NOT TRAINED / NOT VERIFIED**: no MIO-linked trainer, frozen manifest, report, or checkpoint | Excluded from completed results; presence of image folders is not training evidence |
| DenPAR semantic tooth region | Compact U-Net combined-tooth foreground prototype | Code exists; a complete current run-to-report evidence chain is **NOT AVAILABLE** | Included here as an implemented prototype, not a verified completed result |
| DenPAR tooth instances | Mask R-CNN full baseline | Completed; epoch-8 checkpoint, Validation and historical Test reports | Explained in Section 3.1 |
| DenPAR tooth instances | Pseudo-label teacher Mask R-CNN | Completed six-epoch Validation-only research run; best Validation Dice 0.9229 | Supplementary experiment; no Test evaluation |
| DenPAR tooth instances | Pseudo-label student Mask R-CNN | Completed four-epoch run using accepted pseudo masks; best Validation Dice 0.9225 | Did not establish improvement over the final full baseline |
| DenPAR bone line | Small U-Net 128-pixel baseline | Completed historical baseline; Validation F1 0.521 and historical Test F1 0.479 under its scaled tolerance | Grouped in Section 3.2 |
| DenPAR bone line | Small U-Net 256-pixel run | Completed; Validation F1 0.541 and historical Test F1 0.490 | Grouped in Section 3.2; modest localization improvement only |
| DenPAR bone line | V2 low-resource/letterboxed pilots | Completed development pilots; later paired evaluation was weaker than v3 | Grouped as the v2 comparator |
| DenPAR bone line | V3 ResNet-18 U-Net pilots and tol9 run | Completed after interrupted/retry attempts; retained Validation checkpoint | Explained in Section 3.2 |
| DenPAR bone line | Component cleanup plus skeleton post-processing | Validation-only, no retraining; rejected after F1 decreased | Explained in Section 3.2 and shown as non-training analysis |
| DenPAR CEJ/apex | Early unbalanced 256-pixel heatmap model | Completed but collapsed toward background | Superseded; no positive performance claim |
| DenPAR CEJ/apex | Balanced 12-epoch heatmap model | Completed; weak Validation CEJ/apex F1 | Explained in Section 3.3 as the earlier baseline |
| DenPAR CEJ/apex | Thirty-epoch whole-image experimental retrain | Completed on 8 November; frozen Validation only | Explained in Section 3.3 |
| DenPAR CEJ/apex | Thirty-epoch top-down oracle-crop model | Completed on 8 November; did not improve | Explained in Section 3.4 |
| DenPAR CEJ/apex | Predicted-Mask-RCNN top-down condition | **NOT RUN** after the oracle-crop stopping rule was met | Explicitly stopped, not missing data |
| Perio-KPT landmarks | Gate-2 v1 fold-0 landmark pilots | Completed, including the resumable 30-epoch run | Development predecessor to the main CV study |
| Perio-KPT landmarks | Gate-3 v2 class-aware pilot | Completed fold-0 low-resource pilot | Superseded/rejected development branch; not expanded to final evaluation |
| Perio-KPT landmarks | V2.1 and auxiliary tiny-overfit checks | Completed on eight fixed crops to test optimization and loss implementation | Engineering gates only, not generalization evidence |
| Perio-KPT landmarks | Structured decoder | Inference-only analysis; no optimizer or new training | Not counted as a trained model experiment |
| Perio-KPT landmarks | Geometry-target auxiliary-loss pilot | Completed fold-0 pilot; did not improve | Explained in Section 4.2 |
| Perio-KPT landmarks | V1 five-fold, three-seed CV | All 15 development runs completed | Explained in Section 4.1 |
| Perio-KPT landmarks | 384-pixel fold-0 pilots | Completed development pilots; not promoted to full CV | Retained as resolution experiments, not final evidence |
| Perio-KPT landmarks | RL-m/RL-d endpoint-weight-2.0 pilot | Completed matched fold-0 comparison; did not improve | Explained in Section 4.2 |
| Perio-KPT RBL | Direct RBL smoke and fold-0 regression pilot | Completed; uncertainty coverage too low for release | Explained in Section 4.3 |
| Gingivitis MGI | Original Faster R-CNN pilot | Completed early Validation pilot | Superseded by later development variants |
| Gingivitis MGI | Ordinal-v2 detector pilot | Completed pilot with an auxiliary ordinal loss | Did not become the final selected approach |
| Gingivitis MGI | Combined-v3 pilot | Completed 15-epoch development run | Earlier single-stage comparison |
| Gingivitis MGI | Augmentation-v4 pilot | Completed 15-epoch development run; Validation analysis available | Earlier single-stage comparison; representative image shown above |
| Gingivitis MGI | Two-stage-v5 ResNet detector/classifier | Completed with multiple smoke/preparation runs and Validation pilots | Explained in Section 5 |
| Gingivitis MGI | Two-stage-v5 EfficientNet-B0 crop classifier | Completed; failed the connected promotion rule | Explained in Section 5 |
| Gingivitis MGI | Two-stage-v5 balanced ResNet seed-42 | Completed and connected to the current Validation audit | Explained in Section 5; grading remains weak |
| BRAR severity | Image-only ResNet-18 | Completed seed-42 baseline | Explained in Section 6 |
| BRAR severity | Image plus safe-metadata ResNet-18 | Completed negative secondary comparison | Explained in Section 6 |
| BRAR severity | Ordinal versus cross-entropy ResNet-18 CV | Completed development OOF comparison; interval did not establish a difference | Ordinal retained for the ordered-target rationale, not performance superiority |
| BRAR severity | ResNet-18, EfficientNet-B0 and DenseNet-121 backbone screen | Completed feasibility screen; DenseNet was only a one-epoch feasibility run | Explained in Section 6 with its evidence limit |
| BRAR severity | Full EfficientNet-B0 development CV | Completed; point estimate higher but paired interval crossed zero | Explained in Section 6; no holdout access |
| BRAR severity | Fixed-embedding RBF SVM and XGBoost | Completed five-fold development comparison | Explained in Section 6 |
| BRAR severity | Frozen ordinal ResNet-18 holdout run | Completed on historically re-exposed Testing; model development closed | Explained in Section 6 |
| BRAR explanation | Grad-CAM export | No model retraining; nine preselected correct Validation examples | Qualitative figure only |

The pseudo-label experiment reports are available in the [teacher evidence](../artifacts/denpar-pseudolabel/teacher/evaluation_report.json) and [student evidence](../artifacts/denpar-pseudolabel/student/evaluation_report.json). The broader executable training-code inventory is maintained in [dataset contents and training code](dataset_contents_and_training_code.md).

### Completeness boundary

Within the local repository, the table includes every identified **model family and substantive training variant** with a script, saved model directory, or experiment report. It deliberately does not treat each of the following as a separate scientific experiment:

- smoke runs that only checked execution;
- retries of an interrupted run with the same protocol;
- tiny-overfit checks used to validate implementation;
- checkpoint-reload tests;
- post-training error audits, threshold analyses, Grad-CAM generation, ensembles, and post-processing unless they changed a scientific decision;
- model ideas that were discussed but never implemented or trained, such as U-Net++ and DeepLabV3+ comparisons.

This distinction prevents the experiment count from being inflated by engineering checks while still preserving those checks in the artifact directories.

## 9. Experiments that remain blocked or not completed

- The general binary periodontal-disease and general severity classifiers were implemented but not trained on the prepared project manifest because sufficient expert-validated labels were not available. Their current result is **BLOCKED**, not zero performance.
- The Perio-KPT 18-image final holdout remains **NOT EVALUATED** for the current unsettled landmark/RBL configuration.
- The DenPAR top-down predicted-mask condition was intentionally **NOT RUN** because the more favourable oracle-crop condition did not improve.
- Clinical diagnosis, periodontal staging/grading, progression prediction, prognosis, and treatment recommendation remain **NOT AVAILABLE** from these training studies.

## 10. Overall interpretation

The experiments established useful but task-specific findings. DenPAR Mask R-CNN provides strong tooth-instance segmentation evidence, and the v3 model is the strongest current bone-line localizer. The newer DenPAR landmark retrain improved exploratory whole-image landmark results, but the top-down crop alternative did not improve. Perio-KPT landmark training remains below a simple RBL baseline and should not proceed to the protected holdout. Gingivitis localization is comparatively strong, while MGI grading remains difficult. BRAR provides frozen whole-panoramic severity evidence around 0.5 to 0.6 macro-F1, with important exposure, independence, and shortcut-learning limitations.

The combined body of work supports a research annotation and structural-review prototype. It does not support autonomous clinical periodontal assessment. Any future experiment should use a new versioned output directory, preserve frozen IDs and previous artifacts, predeclare its candidate and decision rule, select only on Validation, and avoid final-holdout evaluation until the model and measurement definition are fixed.
