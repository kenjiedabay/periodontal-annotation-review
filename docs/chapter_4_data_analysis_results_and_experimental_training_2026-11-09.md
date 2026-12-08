# CHAPTER 4

# DATA ANALYSIS, EXPERIMENTAL TRAINING, AND RESULTS

**Evidence cut-off:** 2 December 2026. Results added after 9 November are explicitly identified as Validation-only development evidence.

## 4.1 Introduction

This chapter presents the analysis of the datasets, the experimental model-training process, and the results produced by the periodontal annotation and review system. The project used separate models because the available datasets contain different image types and annotation targets. DenPAR contains radiographic structural annotations, Perio-KPT contains tooth-level landmarks, the gingivitis dataset contains intraoral gingival regions with Modified Gingival Index (MGI) grades, and BRAR contains whole-panoramic bone-resorption severity levels. Consequently, the numerical results from one dataset cannot be interpreted as performance on another task.

The evaluation followed an evidence-preserving procedure. Data and split manifests were checked before training; smoke tests were used to verify execution but were not treated as performance evidence; checkpoints were selected using Validation data; and protected Test or holdout partitions were excluded from model selection. Results are reported as structural localization, landmark localization, annotation-derived geometric measurement, gingival-region grading, or panoramic severity classification according to the actual target. Unsupported clinical outcomes are reported as **NOT AVAILABLE**, **NOT EVALUATED**, **UNVERIFIED**, or **BLOCKED**.

## 4.2 Data Analysis

### 4.2.1 Dataset composition and target separation

Table 4.1 summarizes the datasets used by the principal experiments.

**Table 4.1. Dataset composition and experimental role**

| Dataset | Image type | Available target | Analyzed partition structure | Experimental role |
| --- | --- | --- | --- | --- |
| DenPAR | Periapical radiographs | Tooth masks, image-level bone lines, and image-level CEJ/apex points | Official Mask R-CNN run: 650 Training, 150 Validation, 200 historical Testing; remediated manifests: 645/147/198 | Tooth segmentation, bone-line localization, and exploratory CEJ/apex localization |
| Perio-KPT | Periapical radiographs and tooth crops | Tooth/root class and anatomical landmark coordinates | 175 development images in five supplied 140/35 folds; 18-image protected holdout | Tooth-level landmark localization and annotation-derived RBL experiments |
| Gingivitis | Intraoral photographs | Twelve gingival boxes per image with MGI0-MGI4 labels | 707 Training, 180 Validation, 174 frozen Test | Gingival-region localization and ordinal MGI grading |
| BRAR | Panoramic radiographs | Whole-image Levels 1-3 and metadata | 690 Training, 149 Validation, 149 historical Testing | Supplementary whole-panoramic severity classification |

The project also contained additional image collections and generic classification code. Their presence was not accepted as evidence of completed training. In particular, the generic binary disease and general severity classifiers were blocked by insufficient eligible expert-validated records, and no dedicated MIO-linked training manifest, report, or checkpoint was established.

### 4.2.2 DenPAR analysis

The original DenPAR Mask R-CNN experiment retained the official 650/150/200 image partitions because it was a historical completed run. A later leakage-remediation audit produced derived manifests containing 645 Training, 147 Validation, and 198 historical exposed Testing images, with ten exclusions. The remediated Testing partition remains historically exposed and therefore cannot serve as a pristine independent final evaluation.

DenPAR supplies tooth masks and radiograph-level point or line annotations, but it does not provide a confirmed tooth identifier for every CEJ point, apex point, and bone-line segment. This prevents automatic nearest-neighbour pairings from being treated as verified tooth-level clinical measurements. The zero-record reviewed structural dataset at the time of analysis confirmed that no fully expert-confirmed line/CEJ/apex correspondence set was yet available for training an autonomous clinical measurement model.

Patient identifiers were unavailable. Patient-level separation and independence are therefore **UNVERIFIED**, even when exact-image duplicate checks pass.

### 4.2.3 Perio-KPT analysis

The Perio-KPT development set contained 175 radiographs and 696 annotated objects, with an average of 3.98 objects per image. The object distribution was imbalanced: 333 single-root, 151 double-root, 33 triple-root, 49 ARR-region, and 130 PLS-region objects in the source EDA. The 18-image holdout contained 78 objects. One holdout row in `Image24` was malformed, and one development object in `Image190` had a bounding box outside the image; these rows were rejected without modifying the source files.

The manifest audit verified 193 image hashes and found no exact development-versus-holdout overlap. However, `Image92` and `Image96` were exact byte duplicates that crossed Training and Validation in folds 2 and 4. `Image125` and `Image73` were a perceptual-hash review candidate rather than confirmed exact duplicates. Patient grouping information was unavailable.

The audit produced 1,137 assessable annotation-derived RBL surfaces from 1,158 possible surfaces. The mean was 19.60%, the median was 16.70%, and the 5th-to-95th percentile range was 5.80% to 43.58%. The mild, moderate, and advanced bands were descriptive geometric groupings, not periodontal stages. The exact duplicate pair also had different annotations: across eight RBL surfaces, the mean absolute difference was 3.82 percentage points, with a maximum difference of 16.34 points. This single pair indicates annotation variability but is not a general inter-rater reliability estimate.

### 4.2.4 Gingivitis analysis

The frozen gingivitis split contained 1,061 images and 12,732 retained MGI boxes. Every image contained exactly 12 boxes and no parsing errors were reported. The label distribution was strongly imbalanced.

**Table 4.2. Gingivitis MGI box distribution**

| Split | Images | Boxes | MGI0 | MGI1 | MGI2 | MGI3 | MGI4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 707 | 8,484 | 232 | 1,201 | 2,112 | 3,254 | 1,685 |
| Validation | 180 | 2,160 | 29 | 304 | 770 | 747 | 310 |
| Test | 174 | 2,088 | 33 | 290 | 875 | 689 | 201 |
| Total | 1,061 | 12,732 | 294 | 1,795 | 3,757 | 4,690 | 2,196 |

MGI0 represented only 2.31% of all boxes. The distribution also shifted across partitions: MGI3-MGI4 comprised 58.22% of Training boxes, 48.94% of Validation boxes, and 42.62% of Test boxes. The numeric image-ID block was associated with MGI distribution, making acquisition or ordering a potential confound. Image ID was therefore excluded as a predictive feature and was not interpreted as disease progression.

The leakage audit found no retained or cross-split exact-file or exact-pixel duplicate groups. Five near-duplicate candidates were reviewed, with none confirmed and none unresolved. Patient identifiers were unavailable, so the evaluation remains image-level and duplicate-controlled rather than patient-independent.

### 4.2.5 BRAR analysis

BRAR contained 988 complete image-metadata pairs with no missing target values and no exact duplicate groups detected by the release audit. The Level distribution was imbalanced: 170 Level 1, 560 Level 2, and 258 Level 3 records. The class-stratified seed-42 split was 690 Training, 149 Validation, and 149 Testing records.

The target Level is derived from bone-resorption information. To prevent direct target leakage, `Bone resorption`, `Bone resorption Age`, and `Level` were forbidden as predictor inputs. The image-only model used only the panorama. The secondary metadata experiment was restricted to age, gender, missing-teeth count, implant count, residual-root count, and functional-tooth information.

The shortcut audit showed that age alone produced development macro-F1 of approximately 0.418, while simple image statistics produced approximately 0.37. These values do not prove that the fine-tuned CNN used those shortcuts, but they show that non-localized proxy signal exists and require conservative interpretation. Patient identifiers were unavailable, and the Testing partition had historical exposure.

## 4.3 Experimental Training

### 4.3.1 Training controls

The experimental procedure used the following common controls:

1. Source images and annotations were not silently changed to improve a model result.
2. Data were divided before augmentation, and source-image groups were retained within a partition when grouping information was available.
3. Smoke tests checked finite loss, data loading, checkpoint creation, and GPU execution only.
4. Validation data were used for checkpoint and threshold selection.
5. Test or final-holdout data were not used for hyperparameter selection.
6. New experiments used separate output folders so that previous checkpoints and predictions remained reproducible.
7. Long CUDA runs recorded temperature and memory telemetry where supported.
8. A candidate that did not improve under its predeclared pilot rule was not automatically expanded to a larger training budget.

### 4.3.2 DenPAR tooth-instance models

**Why the algorithm was chosen.** Mask R-CNN was selected because DenPAR contains a separate mask for each tooth. The model predicts a bounding box, class score, and pixel mask for every instance, allowing adjacent or overlapping teeth to remain separate. A conventional semantic U-Net predicts one combined foreground region and can merge neighbouring teeth, making it less suitable for the later per-tooth crop workflow. ResNet-50-FPN also provides multi-scale features for teeth of different sizes.

**How the model was trained.** The principal tooth-instance model was Mask R-CNN with a ResNet-50 Feature Pyramid Network backbone initialized from COCO weights. Images underwent percentile normalization, CLAHE, aspect-ratio-preserving resizing, and zero-padding to 1024 x 1024 pixels. All layers were fine-tuned for a maximum of ten epochs using SGD, learning rate 0.0001, momentum 0.9, weight decay 0.0001, batch size 1, seed 42, automatic mixed precision, gradient clipping, and Validation Dice for checkpoint selection. Epoch 8 was selected. Predicted and reference instances were matched at IoU 0.50, with the final mask-score threshold fixed at 0.50.

A separate pseudo-label study tested whether high-confidence teacher masks could increase the effective training set without manually creating new masks. It trained a six-epoch Mask R-CNN teacher and a four-epoch student. The student incorporated 1,390 accepted pseudo-labelled instances from 324 images. Both were Validation-only research experiments and did not evaluate Testing. They were retained as supplementary training evidence rather than replacements for the stronger final baseline because pseudo-labels are model-generated supervision, not new expert ground truth.

A compact semantic U-Net tooth-region prototype also existed in the implementation. It predicted a combined foreground region instead of separate tooth instances. A complete current run-to-report evidence chain for this prototype was **NOT AVAILABLE**, so no result was attributed to it.

### 4.3.3 DenPAR bone-line and landmark models

**Why the bone-line algorithm was chosen.** Bone-level annotations are thin spatial structures, so the task was formulated as pixel segmentation rather than whole-image classification. A U-Net-style encoder-decoder preserves spatial detail through skip connections while using deeper features to distinguish anatomical structures from background. The v3 model used a pretrained ResNet-18 encoder to improve feature extraction without the memory cost of a larger backbone, and 384-pixel input to retain more line detail.

**How the bone-line model was trained.** The first baseline used a small U-Net at 128 pixels, followed by a 256-pixel version. The v3 experiment used a pretrained ResNet-18 encoder with a U-Net-style decoder at 384 pixels. It used letterboxed CLAHE-processed images, three-pixel line targets, focal/Tversky-style loss, AdamW, mixed precision, batch size 2 with gradient accumulation, seed 42, gradient clipping, Validation threshold selection, and thermal safeguards. The run stopped after four epochs, with epoch 2 selected.

**Why heatmaps were chosen for CEJ and apex points.** Each radiograph contains multiple points whose count varies by image, and the source annotations do not provide a stable point-to-mask identifier. A two-channel heatmap model can represent any number of CEJ and apex candidates and preserves spatial uncertainty better than directly regressing a fixed coordinate vector. The later top-down experiment tested whether restricting the field of view to one tooth would reduce anatomical ambiguity.

**How the landmark models were trained.** The first unbalanced CEJ/apex heatmap model collapsed toward background. A balanced 12-epoch model was then trained at 256 pixels using separate CEJ and apex heatmap channels and balanced positive/negative loss. On 8 November, a pre-registered exploratory whole-image retrain used a passing one-epoch smoke gate followed by a fixed 30-epoch seed-42 pilot. Testing was not read. A subsequent top-down model trained on one oracle-mask crop per tooth for 30 epochs, using 2,642 Training crops and 600 Validation crops. Because DenPAR points are not natively linked to masks, the top-down experiment used a nearest-mask geometric proxy.

### 4.3.4 Perio-KPT landmark and RBL models

**Why the algorithm was chosen.** Perio-KPT supplies tooth boxes and sparse anatomical landmarks rather than disease masks. A tooth-crop heatmap model was selected because it preserves the spatial distribution of each landmark, supports missing-landmark masks, and reduces the scale variation present in full radiographs. ResNet-18 was used as a comparatively lightweight pretrained encoder that fit the available RTX 3050 memory. The 11-channel decoder kept anatomically different landmarks separate.

**How the model was trained.** Tooth boxes were expanded, cropped, aspect-ratio preserved, and padded to 256 x 256 pixels. Available points were converted to Gaussian heatmaps, while unavailable landmarks were excluded from the loss. The full v1 study completed five folds and three seeds, producing 15 runs. Each run allowed a maximum of 50 epochs with early-stopping patience 10, AdamW learning rate 0.0003, weight decay 0.0001, batch size 4, mixed precision, and thermal thresholds of 75 C for pause, 68 C for resume, and 80 C for termination. The protected 18-image holdout was not evaluated.

Development branches included v2 class-aware decoding, v2.1 and auxiliary tiny-overfit checks, structured decoding, geometry-target auxiliary loss, 384-pixel resolution pilots, RL-m/RL-d endpoint weighting, and direct RBL regression. Tiny-overfit and smoke runs were engineering checks rather than independent generalization studies. The structured decoder was inference-only and did not train a new model.

**Why and how direct RBL regression was tested.** Direct regression was included as a diagnostic alternative to the landmark-to-ratio pipeline. It asked whether a model could predict mesial and distal annotation-derived percentages without accumulating separate CEJ, bone-level, and apex localization errors. The fold-0 model initialized its visual encoder from the v1 landmark checkpoint, used 256-pixel tooth crops, AdamW with learning rate 0.0001, batch size 2 with gradient accumulation, seed 42, no augmentation, a maximum of ten epochs, and early stopping. It remained a one-fold development experiment and was not treated as interchangeable with landmark-derived RBL.

### 4.3.5 Gingivitis MGI models

**Why the algorithm was chosen.** Each intraoral photograph contains 12 localized gingival regions, so an object detector was required before grade assignment. Faster R-CNN was selected because it jointly proposes and refines multiple regions in one image. The later two-stage design deliberately separated class-agnostic localization from ordinal grading so that a correct box with an incorrect MGI grade could be diagnosed independently. A ResNet crop classifier was retained as the primary lightweight baseline, while EfficientNet-B0 was tested as a controlled alternative.

**How the model was trained.** Early experiments trained a single Faster R-CNN detector with categorical or ordinal variants, followed by combined-v3 and augmentation-v4 pilots. In the later two-stage design, the detector was trained first, its crops were cached, and a dual-head crop classifier learned categorical and ordered-grade information. The selected balanced ResNet seed-42 pilot used balanced crop sampling, trained the detector for two epochs, allowed up to nine classifier epochs, and selected classifier epoch 5 on Validation. Testing was not used.

### 4.3.6 BRAR severity models

**Why the algorithm was chosen.** BRAR provides one ordered Level for each complete panoramic image and no tooth-level lesion masks. The task was therefore formulated as whole-image ordinal classification. ResNet-18 was selected as a data-efficient pretrained baseline appropriate for the 988-image dataset and available GPU memory. Ordinal output was retained because Levels 1, 2, and 3 have an inherent order, although its performance advantage over ordinary cross-entropy was not established. SVM, XGBoost, EfficientNet-B0, and DenseNet-121 were used as controlled comparisons rather than assumed replacements.

**How the model was trained.** The BRAR baseline fine-tuned an ImageNet-pretrained ResNet-18 for three ordered Levels. Grayscale panoramas were repeated across three channels, normalized using ImageNet statistics, and augmented only in Training. The initial image-only and safe-metadata experiments used 20 epochs, batch size 16, AdamW with learning rate 0.0001 and weight decay 0.0001, class weighting, seed 42, and Validation macro-F1 checkpoint selection.

The later development comparison used the combined 839 Training and Validation records in five stratified folds. It compared ordinal and cross-entropy ResNet-18 training, EfficientNet-B0, a one-epoch DenseNet-121 feasibility run, and fixed ResNet-18 embeddings classified by RBF SVM or XGBoost. Testing was excluded from development comparisons. Only the frozen ordinal ResNet-18 received the historically re-exposed holdout evaluation.

### 4.3.7 Algorithm selection summary

**Table 4.3. Relationship between annotation type and selected algorithm**

| Target | Selected algorithm | Selection rationale |
| --- | --- | --- |
| Separate tooth masks | Mask R-CNN ResNet-50-FPN | Preserves individual tooth instances and provides boxes plus masks |
| Thin bone-line pixels | ResNet-18 U-Net-style segmentation | Combines multiscale features with spatially detailed decoding |
| Multiple CEJ/apex points | Two-channel heatmap localization | Supports a variable number of spatial points and uncertainty |
| Tooth-level anatomical landmarks | ResNet-18 with 11 heatmap channels | Uses tooth crops, missing-landmark masks, and separate anatomical outputs |
| Gingival boxes plus ordered MGI labels | Faster R-CNN plus crop classifier | Separates localization error from ordinal grade error |
| Whole-image ordered BRAR Levels | Ordinal ResNet-18 | Matches panoramic image-level supervision and ordered classes |
| Classical BRAR comparison | Fixed ResNet embeddings plus SVM/XGBoost | Tests classifier-family effects while holding the visual representation fixed |

## 4.4 Results

### 4.4.1 Main quantitative results

**Table 4.4. Principal experimental results**

| Task and model | Evaluation set | Principal results | Evidence status |
| --- | --- | --- | --- |
| DenPAR Mask R-CNN | Validation, 150 images | Dice 0.9448; IoU 0.8974 | Validation-selected structural result |
| DenPAR Mask R-CNN | Historical Test, 200 images | Dice 0.9400; IoU 0.8905; precision 0.9248; recall 0.9603 | Historical exposure; not pristine final generalization |
| DenPAR pseudo-label teacher | Validation | Best Dice 0.9229 | Validation-only supplementary experiment |
| DenPAR pseudo-label student | Validation | Best Dice 0.9225 | Did not establish improvement over final baseline |
| DenPAR bone-line v3 | Paired Validation, 147 images | Precision 0.8521; recall 0.8706; F1 0.8472; normalized symmetric distance 0.0148 | Strongest current bone-line checkpoint; expert review pending |
| DenPAR whole-image CEJ/apex retrain | Frozen Validation, 147 images | CEJ F1 0.5772; apex F1 0.3880; S3 MAE 14.72 points, 95% CI 12.77-16.76; coverage 87.8% | Exploratory and oracle-mask assisted |
| DenPAR top-down oracle crops | Frozen Validation, 147 images | CEJ F1 0.542; apex F1 0.277; S3 MAE 20.47 points, 95% CI 17.44-23.75; coverage 56.7% | Did not improve in this pilot |
| Perio-KPT v1 CV | Five-fold x three-seed Validation | Root NME 0.2305 +/- 0.0129; PCK@0.10 0.5129; RBL MAE 20.91 +/- 1.94 points | Development CV; duplicate caveat |
| Perio-KPT v1 CV | Same development predictions | Band macro-F1 0.4152; QWK 0.1928; RBL bias +16.88 points | Not ready for holdout scoring |
| Gingivitis balanced two-stage ResNet | Validation | Region recall 0.9773; connected macro-F1 0.3026; matched grade MAE 0.6627 | Grading bottleneck; Test untouched |
| BRAR ordinal ResNet-18 | Development OOF, 839 images | Macro-F1 0.5897; QWK approximately 0.50 | Five-fold development evidence |
| BRAR ordinal ResNet-18 | Historical holdout, 149 images | Macro-F1 0.5817, 95% CI 0.4929-0.6643; QWK 0.5112, 95% CI 0.3916-0.6280; MAE 0.4161 | Frozen, historically re-exposed holdout |

### 4.4.2 DenPAR results

The Mask R-CNN result was the strongest structural localization result in the repository. Validation and historical Test Dice values were similar, but this should not be described as independent clinical generalization because the Test partition had prior exposure, cross-partition data-quality concerns existed in the original release, and patient identities were unavailable. Figure 4.1 shows that Validation Dice and IoU improved across training and reached their maximum at epoch 8, supporting the recorded checkpoint choice.

![Figure 4.1. Mask R-CNN Validation learning curve](../models/tooth_instance_maskrcnn_baseline/full_run/plots/learning_curve_summary.png)

*Validation Dice and IoU rose through epoch 8 and decreased slightly afterward. This supports selecting epoch 8 instead of the final epoch 10.*

The paired bone-line comparison showed that v3 improved on v2 under a standardized Validation protocol: F1 increased from 0.6319 to 0.8472 and normalized symmetric distance decreased from 0.0358 to 0.0148. Nevertheless, anatomical expert review remained pending. A fixed cleanup-and-skeleton post-processing candidate reduced F1 from 0.867 to 0.834 in its separate protocol and was rejected.

The 30-epoch whole-image CEJ/apex retrain improved exploratory landmark detection relative to the earlier balanced baseline, but its apex F1 remained substantially lower than CEJ F1. The top-down oracle-crop model did not improve: its S3 MAE increased to 20.47 points and coverage decreased to 56.7%. Because the favourable oracle-crop condition did not improve, the predicted-Mask-RCNN crop condition was not run.

Figure 4.2 shows a representative Mask R-CNN output.

![Figure 4.2. DenPAR Mask R-CNN tooth-instance segmentation](../models/tooth_instance_maskrcnn_baseline/full_run/qualitative_predictions/1.png)

*The predicted and reference tooth-mask boundaries show close agreement. The figure demonstrates structural tooth segmentation, not periodontal lesion detection.*

Figure 4.3 shows a saved 256-pixel bone-line output. The broad responses on enamel and root edges visually support the decision to treat tolerant pixel F1 cautiously and to continue with the higher-resolution v3 architecture.

![Figure 4.3. Earlier 256-pixel bone-line prediction](../models/bone_line_unet_256/test_example.png)

*Red regions show false-positive responses extending beyond the intended bone line, while the small green reference segment illustrates the thin target. The image explains why a higher-resolution encoder-decoder and distance-aware evaluation were needed.*

Figure 4.4 shows a saved overlay from the exploratory landmark evaluator.

![Figure 4.4. DenPAR whole-image landmark and structural overlay](../artifacts/denpar-landmark-experimental-retrain-2026-11-08/validation-eval/overlays/Validation_1148.png)

*Several predictions occur outside plausible tooth anatomy. This example illustrates why aggregate landmark results were not converted into a clinical automatic-RBL claim.*

### 4.4.3 Perio-KPT results

All 15 full v1 development runs completed. Excluding the known exact duplicate pair changed root NME only from 0.2305 to 0.2306 and RBL MAE from 20.91 to 20.95 points. The duplicate did not explain the poor RBL performance, although its presence prevents the study from being called leakage-free.

The fold-local constant-median baseline achieved approximately 8.9-point RBL MAE, substantially better than the learned Euclidean landmark pipeline at 20.9 points. A three-seed ensemble improved Euclidean RBL MAE to approximately 16.0 points but remained worse than the constant baseline. Oracle substitution showed that predicted CEJ and bone-level landmarks, rather than apex landmarks, generated most of the RBL error.

An axial-projection calculation reduced single-model MAE to approximately 10.1 points and ensemble MAE to approximately 9.05 points. However, it changed the original Euclidean RBL definition. It was therefore retained as an experimental measurement analysis rather than used to revise the model result.

The geometry-loss pilot and endpoint-weighting pilot did not improve their matched controls.

**Table 4.5. Perio-KPT development ablations**

| Comparison | Control | Candidate | Decision |
| --- | ---: | ---: | --- |
| Geometry pilot mean landmark error | 35.69 px | 41.15 px | Candidate worsened |
| Geometry pilot PCK@0.05 | 48.65% | 42.67% | Candidate worsened |
| Geometry mesial/distal RBL MAE | 30.95/30.85 | 49.02/37.61 | Candidate worsened |
| Endpoint-weight root NME | 0.2331 | 0.2510 | Candidate worsened |
| Endpoint-weight PCK@0.10 | 51.22% | 45.21% | Candidate worsened |
| Endpoint-weight band macro-F1 | 0.433 | 0.326 | Candidate worsened |

The direct RBL regression pilot achieved 5.98-point MAE using ground-truth crop boxes, and connected predicted boxes produced mesial/distal MAE of 5.44/6.79 points. However, its uncertainty gate accepted only approximately 1%-2% of surfaces, root class was unresolved in the connected path, and evaluation used only fold 0. It was therefore not released as a measurement or screening system.

![Figure 4.5. Perio-KPT typical landmark-error example](../artifacts/perio-kpt-landmarks/cv/v1-256-fp32-batch2-fold0-development-control-rerun-2026-11-05/fold0_seed42/error_analysis/examples/typical_1_Image174_object-2.png)

*Green circles and red crosses represent paired landmark locations in a typical error-analysis crop. Even moderate localization error can be amplified when landmarks are combined into an RBL ratio.*

### 4.4.4 Gingivitis results

The balanced two-stage ResNet detector localized most Validation regions, with 0.9773 matched localization coverage across 2,111 regions. The connected macro-F1 was only 0.3026, and crop-classifier macro-F1 was 0.3338. MGI0 recall was 0.069 in crop classification and zero in the connected class-specific evaluation. These results show that grade classification, especially for the rare MGI0 class, was the primary bottleneck.

The EfficientNet-B0 crop classifier reached crop macro-F1 0.3391 but connected macro-F1 only 0.2365 and matched grade MAE 0.9119. It failed the promotion rule and was not selected. The result does not establish that EfficientNet is generally inferior; it shows only that it did not improve under this pilot protocol.

A later effective-loss classifier comparison was audited on the same frozen Validation manifest. It produced 958 correctly graded matched regions and 1,161 matched grade errors, with 41 unmatched reference regions and 25 unmatched predictions; matched grade MAE was 0.6673. This candidate was evaluated on Validation only, did not use Test labels, and was retained as exploratory error evidence rather than a replacement for the selected reported model. The result confirms that grade assignment, rather than basic region localization, remains the principal limitation.

![Figure 4.6. Gingivitis region and grade comparison](../artifacts/gingivitis-detection/augmentation-v4-pilot15-20261013-01/validation_analysis_v1/overlays/typical_00779_f1_0.417.jpg)

*Predicted and reference boxes are often spatially close while their MGI labels differ. This representative earlier-pilot overlay is consistent with the later finding that grading was more difficult than localization.*

### 4.4.5 BRAR results

The original seed-42 image-only ResNet-18 produced Test accuracy 0.564, macro-F1 0.511, and ordinal MAE 0.483. The safe-metadata model produced accuracy 0.550, macro-F1 0.486, and ordinal MAE 0.470. Safe metadata did not improve overall macro-F1, so the image-only branch remained primary.

In the five-fold development comparison, the fine-tuned ordinal ResNet-18 achieved macro-F1 0.5897. The fixed-embedding RBF SVM achieved 0.5098, with paired difference -0.0799 and 95% image-bootstrap interval -0.1213 to -0.0369. XGBoost achieved 0.4872, with difference -0.1025 and interval -0.1471 to -0.0572. These comparisons support only the conclusion that fine-tuning ResNet-18 outperformed the fixed-embedding baselines.

EfficientNet-B0 achieved development macro-F1 0.6233 compared with approximately 0.5900 for ResNet-18. The paired difference was +0.0336 with a 95% interval of -0.0033 to +0.0683. Because the interval crossed zero, EfficientNet was not established as the superior model and did not receive the holdout.

The frozen ResNet-18 holdout macro-F1 of 0.5817 and QWK of 0.5112 were compatible with development CV under wide image-level intervals. This holdout was historically re-exposed and was not used for further tuning.

![Figure 4.7. BRAR Level 2 Grad-CAM example](../artifacts/brar-gradcam-final-2026-11-06/level2_patient_image_000124_33072be7.png)

*The attention map is broad and includes posterior and restorative regions. The nine Grad-CAM exports were preselected correct Validation cases and were not assessed by a dental expert; they are qualitative explanations rather than lesion-localization evidence.*

### 4.4.6 Consolidated training results

Table 4.6 summarizes the principal completed training outcomes. The metrics are task-specific and must not be compared as though they measure the same problem. In particular, structural segmentation, landmark localization, MGI grading, and panoramic severity classification use different image types, labels, units of analysis, and evaluation criteria.

| Model family | Principal completed result | Interpretation for this study |
| --- | --- | --- |
| DenPAR Mask R-CNN tooth-instance segmentation | Validation Dice 0.9448; IoU 0.8974 | Strong structural tooth-instance segmentation result; it does not diagnose periodontal disease. |
| DenPAR ResNet-18 U-Net bone-line model | Validation precision 0.8521; recall 0.8706; F1 0.8472 | The strongest current bone-line localization result; expert review is still required for anatomical correspondence. |
| DenPAR CEJ/apex heatmap retrain | CEJ F1 0.5772; apex F1 0.3880; S3 MAE 14.72 percentage points | Exploratory landmark localization; insufficient for autonomous bone-loss measurement. |
| Perio-KPT v1 landmark model | Five-fold, three-seed Validation RBL MAE 20.91 +/- 1.94 percentage points; band macro-F1 0.4152 | Did not beat the approximately 8.9-point constant-median baseline; protected holdout was not evaluated. |
| Gingivitis two-stage ResNet | Validation region coverage 0.9773; connected macro-F1 0.3026; matched grade MAE 0.6627 | Region localization was strong, but ordinal MGI grading remained the main bottleneck. |
| Gingivitis later effective-loss audit | Validation matched grade MAE 0.6673; 958 correct matched grades and 1,161 matched grade errors | Exploratory Validation-only candidate; it did not establish an improvement over the selected model. |
| BRAR ordinal ResNet-18 | Development macro-F1 0.5897; historically re-exposed holdout macro-F1 0.5817; QWK 0.5112 | Moderate whole-image ordinal classification evidence, not tooth-level localization or clinical diagnosis. |

Across the completed experiments, dense structural labels produced the strongest results. Performance decreased as the task required more uncertain correspondence, such as converting multiple predicted landmarks into a ratio or separating visually adjacent MGI grades. The findings therefore support an expert-supervised research workflow for locating, measuring, reviewing, and prioritizing image findings. They do not support autonomous periodontal diagnosis, staging, grading, prognosis, treatment recommendation, or future progression prediction.

## 4.5 Comparative Analysis of the Experiments

The results show that task performance depended strongly on the type and quality of annotation. Tooth masks provided dense, directly linked supervision and produced high segmentation Dice. Bone-line masks also supported useful structural localization, although expert anatomical review remained necessary. Landmark-to-measurement pipelines were less reliable because small CEJ and bone-level errors were amplified when converted to RBL ratios. In DenPAR, the absence of explicit point-to-tooth correspondence further limited measurement validity.

The gingivitis experiment showed a different pattern: region localization was high, but ordinal grade classification remained weak because the classes were imbalanced and visually adjacent. BRAR achieved moderate image-level severity classification, but its target and metadata contained proxy signals and did not provide lesion-level supervision.

**Table 4.7. Evidence-supported interpretation by model family**

| Model family | Supported interpretation | Unsupported interpretation |
| --- | --- | --- |
| DenPAR Mask R-CNN | Tooth-instance structural segmentation | Periodontal lesion, disease, stage, or treatment detection |
| DenPAR bone line | Radiographic bone-line localization | Verified tooth-level clinical RBL without expert correspondence |
| DenPAR/Perio-KPT landmarks | Experimental anatomical landmark localization | Autonomous diagnosis, stage, grade, or progression |
| Direct RBL regression | Fold-0 annotation-derived geometry experiment | Validated clinical measurement or screening output |
| Gingivitis two-stage model | Gingival-region localization and experimental MGI grading | Radiographic periodontitis diagnosis |
| BRAR ResNet-18 | Whole-panoramic Level 1-3 classification | Tooth/site localization, treatment, or progression |

No model family produced evidence of longitudinal progression because the required same-patient, same-tooth, same-site outcomes over time were unavailable. Clinical fusion using probing depth, clinical attachment level, smoking, diabetes, or treatment outcomes was also not validated by these experiments.

## 4.6 Blocked, Unevaluated, and Rejected Outcomes

- Generic binary periodontal-disease training was **BLOCKED** by the absence of eligible expert-validated binary records.
- Generic expert-labelled severity training was **BLOCKED** by insufficient eligible classes and samples.
- A dedicated MIO experiment was **NOT VERIFIED** because no dataset-linked trainer, frozen split, report, and checkpoint chain was found.
- The Perio-KPT 18-image final holdout remained **NOT EVALUATED** because the model and measurement definition were not sufficiently stable.
- The DenPAR predicted-mask top-down landmark condition was **NOT RUN** after the more favourable oracle-crop condition did not improve.
- Geometry loss, endpoint weighting, bone-line cleanup/skeletonization, and the EfficientNet gingivitis candidate were rejected under their respective pilot decision rules.
- Periodontal diagnosis, clinical stage or grade, prognosis, treatment recommendation, and future progression remained **NOT AVAILABLE** from the completed experiments.

## 4.7 Evidence Provenance

Table 4.8 identifies the principal local evidence used to prepare this chapter. The experimental artifacts, rather than file modification time or model-directory naming, are the authority for the reported results.

**Table 4.8. Principal evidence sources**

| Evidence area | Primary local source |
| --- | --- |
| DenPAR remediated counts and exposure status | [Leakage-remediation summary](../artifacts/denpar-leakage-remediation-v2/summary.md) |
| DenPAR Mask R-CNN configuration and results | [Final model report](../models/tooth_instance_maskrcnn_baseline/full_run/reports/final_model_report.md), [model lock](../models/tooth_instance_maskrcnn_baseline/full_run/reports/final_model_lock.json), and [Test report](../models/tooth_instance_maskrcnn_baseline/full_run/reports/test_report.json) |
| DenPAR bone-line comparison | [Paired v2-v3 report](../artifacts/denpar-bone-line/v2_v3_comparison_final/report.json) |
| DenPAR whole-image and top-down landmarks | [Whole-image retrain report](../reports/denpar_landmark_experimental_retrain_2026-11-08.md) and [top-down report](../reports/denpar_topdown_landmark_experiment_2026-11-08.md) |
| Perio-KPT data integrity and RBL distribution | [Fold audit](../artifacts/perio-kpt-landmarks/audit/fold_audit_2026-10-31.json) |
| Perio-KPT cross-validation and diagnosis | [CV summary](../artifacts/perio-kpt-landmarks/cv/v1-5fold-3seed-2026-10-31/cv_summary.json) and [diagnostics](../artifacts/perio-kpt-landmarks/cv/v1-5fold-3seed-2026-10-31/diagnostics.json) |
| Gingivitis data analysis and split control | [EDA report](../reports/gingivitis_eda_report.md) and [leakage audit](../artifacts/gingivitis-image-level-split-v2/leakage_audit.json) |
| Gingivitis selected two-stage result | [Balanced ResNet pilot](../artifacts/gingivitis-detection/two-stage-v5-balanced-resnet-s42-20261106-01/pilot_report.json) |
| BRAR data audit and frozen result | [Dataset audit](../dataset/brar/brar_audit.json) and [frozen modelling report](../reports/brar_modelling_frozen_2026-11-06.md) |

## 4.8 Chapter Summary

The data analysis identified class imbalance, missing patient identifiers, historical Test exposure, structural correspondence limitations, and dataset-specific leakage risks. These findings determined how the experiments were trained and how their results could be interpreted.

The strongest result was DenPAR tooth-instance segmentation, followed by the v3 bone-line localization result. The DenPAR landmark retrain remained exploratory, and the top-down landmark alternative did not improve. Perio-KPT five-fold, three-seed training completed successfully as an engineering study, but its learned RBL error was worse than a simple fold-local constant baseline, so the protected holdout was not scored. Gingivitis localization was strong while MGI grading remained the bottleneck. BRAR produced a frozen whole-panoramic severity result around 0.5-0.6 macro-F1, subject to patient-independence, historical-exposure, and shortcut-signal limitations.

Taken together, the experiments support a research annotation and expert-review prototype. They do not support autonomous clinical periodontal diagnosis or progression prediction. The complete experiment-family inventory and artifact-level explanation are provided in [Experimental Model Trainings Conducted in the Study](experimental_trainings_summary_2026-11-08.md).
