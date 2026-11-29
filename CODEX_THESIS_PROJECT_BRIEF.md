# Codex Project Brief: Predictive Modeling of Localized Periodontal Disease for Oral Assessment and Treatment Planning

## 1. Purpose of this brief

Use this document as the core project context for understanding and implementing the thesis titled **“Predictive Modeling of Localized Periodontal Disease for Oral Assessment and Treatment Planning.”** The project is an academic computer science research prototype. Its purpose is to investigate whether computer vision and deep learning can assist dental professionals by analyzing dental radiographs, identifying and locating periodontal abnormalities, assessing disease severity, and—only when suitable longitudinal evidence is available—estimating localized progression over time.

Treat the thesis as the source of the research purpose and intended scope. Treat any numerical performance targets in this brief as **provisional engineering goals**, not as results reported by the thesis or established clinical standards. Do not fabricate datasets, model results, expert reviews, citations, or clinical evidence.

## 2. Plain-language explanation of the thesis

Periodontal disease affects the supporting structures around teeth, including the gums and alveolar bone. In ordinary clinical workflows, dentists may use dental examinations, periodontal probing, clinical history, and radiographs to assess the condition. Interpreting images can be difficult, and a static image classification model does not necessarily tell the clinician exactly where an abnormality is or whether it will get worse.

The thesis proposes a computer-based decision-support framework that processes dental X-ray images and relevant available clinical indicators. It aims to provide more than a simple “disease/no disease” label. The intended outputs include:

1. **Current-condition classification:** identify the periodontal condition or assigned severity class represented by the input and its validated labels.
2. **Localized analysis:** mark the periodontal region the model identifies as potentially affected.
3. **Segmentation:** generate a pixel-level mask, using a U-Net-style model, for the anatomical region or abnormality defined by the annotation protocol.
4. **Visual explanation:** generate a Grad-CAM heatmap showing which image regions contributed to a classification prediction. This is an explanatory visualization, not proof that the prediction is medically correct.
5. **Clinical-data integration:** investigate whether structured periodontal indicators improve classification or severity assessment when combined with image features.
6. **Progression analysis:** when suitable longitudinal data are available, measure observed structural changes between baseline and follow-up images and evaluate whether a model can predict future change.
7. **Decision-support interface:** present the available outputs in a readable interface for academic demonstration and expert review.

The intended user is a dentist or dental researcher who can interpret the output in context. The software is a supplementary decision-support prototype, not an autonomous diagnostic system and not a replacement for a licensed dental professional.

## 3. Core research problem

The central research problem is whether a consistent, testable AI pipeline can assist localized periodontal assessment by combining radiographic image analysis, region localization, severity classification, interpretable visual output, and potentially progression modeling.

A high score on one component does not prove success on the others. Classification, segmentation, clinical-data fusion, and time-based forecasting are separate tasks and must be evaluated separately. In particular:

- Correctly classifying an existing abnormality does not prove that its boundary has been segmented accurately.
- A heatmap does not establish diagnostic correctness or explain the model in a complete causal sense.
- Comparing two radiographs and measuring an observed change is not the same as forecasting a future change.
- Simulated future images or heuristic trajectories cannot be presented as validated predictions of what will happen to a patient.
- A model that performs well on one dataset may not generalize to other scanners, clinics, populations, image types, or acquisition conditions.

## 4. Main project goal

**Design, implement, and evaluate a reproducible AI-assisted prototype that analyzes anonymized dental radiographs and available periodontal clinical indicators to classify localized periodontal conditions, segment defined affected regions, produce interpretable visualizations, and evaluate progression prediction only where valid longitudinal reference data exist.**

The system should support research into oral assessment and treatment planning by presenting traceable, measurable outputs and explicitly reporting uncertainty, limitations, and unsupported tasks.

## 5. Research objectives translated into software and experiments

### Objective A — Establish the data and model requirements

- Inventory the available dataset(s), files, image types, labels, clinical fields, patient/case grouping, follow-up timestamps, annotation format, and license or access restrictions.
- Document data quality, missing values, duplicate images, image dimensions, class balance, and the number of valid longitudinal pairs if any.
- Define precisely what each label means and how it is assigned.
- Document preprocessing and model configuration so experiments can be reproduced.

**Evidence of completion:** dataset inventory, data dictionary, quality report, data-splitting rules, annotation guidelines, and saved experiment configuration.

### Objective B — Classify periodontal conditions

- Train or integrate a CNN-based model to extract radiographic image features and classify only the supported periodontal categories.
- Use the actual expert-validated label taxonomy. Do not invent classes to fill gaps.
- Report per-class performance and not just overall accuracy.

**Evidence of completion:** repeatable training/evaluation workflow, class-level metrics, confusion matrix, and results from an untouched test split.

### Objective C — Localize affected regions

- Implement a U-Net-style segmentation component only if image-level or pixel-level expert annotations are available and compatible with the defined task.
- Display the predicted mask over the original image with clear legends.
- Keep the expert reference mask available for quantitative evaluation.

**Evidence of completion:** masks, overlays, examples of successes and failures, Dice score, IoU, and documentation of the annotation method.

### Objective D — Generate interpretable image visualizations

- Implement Grad-CAM or a justified equivalent for the classifier if supported by the chosen model architecture.
- Label the output as a model-attention/explanation visualization, not as a confirmed lesion or ground-truth boundary.
- Make sure visualization generation does not conceal or distort the original X-ray.

**Evidence of completion:** original images, labeled heatmaps, reproducible visualization procedure, and examples showing both appropriate and potentially misleading outputs.

### Objective E — Examine clinical-data integration

- If reliable structured clinical variables are available, compare an image-only model against an image-plus-clinical-data model using the same patient-level data splits.
- Use only variables actually present and sufficiently documented, such as probing depth, clinical attachment loss, bleeding on probing, mobility, age, or other approved periodontal indicators.
- Handle missing clinical values explicitly. Do not silently replace missing measurements with clinically meaningful values.

**Evidence of completion:** documented feature list, missing-data policy, controlled model comparison, and measured difference in macro-F1, recall, or another prespecified metric.

### Objective F — Investigate progression prediction

This is a key thesis ambition but also the component most dependent on the data. Do not claim it is implemented or validated merely because code generates a future-looking graphic.

- First determine whether the dataset contains reliable longitudinal cases: baseline and follow-up data from the same case and corresponding anatomical location, with documented time intervals and usable reference measurements.
- Define the forecast target before training: for example, change in a defined bone-level measurement over a stated interval, or a clearly labeled worsening/stable/improving class if the data and expert labeling support it.
- Split by patient/case before any augmentation or model fitting, so images from the same patient cannot leak across training and testing.
- Compare the prediction model with a simple baseline.
- Evaluate predictions against actual follow-up reference measurements, not images synthesized by the same model.
- If longitudinal evidence is missing or inadequate, implement only an explicitly labeled exploratory demonstration or limit the deliverable to observed-change measurement. State that genuine future progression prediction remains unvalidated.

**Evidence of completion:** definition of the target and time horizon, longitudinal data audit, baseline comparison, MAE/RMSE or appropriate classification metrics, error analysis, and a clear statement of limitations.

### Objective G — Build a useful proof-of-concept interface

The proposed interface should allow a permitted user to:

- Upload or select a supported radiographic image.
- View the original image and any permitted preprocessed version.
- See the predicted classification and severity, with model confidence if meaningfully calibrated.
- View segmentation masks and Grad-CAM heatmaps when those components have been implemented.
- View progression estimates only if the forecasting component has been implemented and evaluated; show the applicable time horizon and caveats.
- See a clear error message when the file is unsupported, clinical data is missing, inference fails, or a requested capability is not available.
- Export or save results without exposing private or identifying information.

The interface must distinguish model outputs from expert-confirmed findings and should never display unsupported predictions as facts.

## 6. Intended technical architecture

Use a modular architecture so each component can be tested independently:

1. **Data layer:** file discovery, metadata, labels, optional clinical variables, patient/case grouping, and longitudinal links.
2. **Data validation layer:** format checks, required-field checks, duplicate and leakage checks, annotation validation, and de-identification checks.
3. **Preprocessing layer:** controlled resizing, normalization, optional noise handling, and task-appropriate augmentation. Record the exact transformation parameters. Apply augmentation only to training data, not to the untouched test set.
4. **Classification layer:** CNN feature extraction and classification of the actual supported label categories.
5. **Segmentation layer:** U-Net or an appropriate variant for the defined segmentation target, trained with reference masks.
6. **Clinical fusion layer:** optional integration of structured clinical variables, implemented only where the records support it.
7. **Progression layer:** optional time-based model or change-prediction module. The thesis mentions LSTM, but does not fully define a finalized temporal architecture; choose and justify a method only after auditing the data. Do not force an LSTM if the data volume or structure is unsuitable.
8. **Explainability layer:** Grad-CAM or appropriate alternative for the classification model, with clear interpretation limits.
9. **Evaluation layer:** task-specific metrics, confusion matrices, error analysis, baseline comparisons, and saved reports.
10. **User interface layer:** display model outputs and status clearly, without giving autonomous diagnosis or prescribing treatment.

The thesis names Python, OpenCV, TensorFlow/PyTorch, Grad-CAM, and a Jupyter or GPU-supported training environment. In an existing repository, inspect and respect the established stack. In a new implementation, choose one primary deep-learning framework unless there is a documented reason to use both. Do not add unnecessary dependencies.

## 7. Proposed measurable outcomes and provisional targets

The following numbers are **suggested engineering goals for planning and experimentation**. They are not stated findings in the thesis, not guaranteed achievable values, and not clinical acceptance standards. Review them with the academic adviser and qualified dental evaluators after the dataset is examined. Do not manipulate splits, labels, or thresholds simply to hit a target.

### Classification

- Initial goal: accuracy ≥ 85%.
- Initial goal: precision ≥ 80%.
- Initial goal: recall/sensitivity ≥ 85% for the disease-positive class, where appropriate.
- Initial goal: macro-F1 ≥ 0.82.
- Initial goal: Cohen’s Kappa ≥ 0.70 relative to the defined reference labels or expert ratings, where applicable.
- Always report per-class results, class support, a confusion matrix, and uncertainty or confidence intervals where feasible.
- If classes are imbalanced, do not rely on accuracy alone.

### Segmentation

- Initial goal: Dice coefficient ≥ 0.75.
- Initial goal: IoU ≥ 0.60.
- These metrics require reference masks created or approved using a documented annotation protocol. Do not report them when only image-level labels exist.

### Progression forecasting

- Define the actual prediction target and forecast horizon before training.
- Report MAE and/or RMSE for a continuous structural-change target; for a categorical target, report class-level precision, recall, F1, and confusion matrix.
- Compare with a simple baseline evaluated on the same held-out cases.
- A provisional goal is to reduce MAE by at least 10% compared with the baseline, but only if valid longitudinal data and a meaningful measurement scale are available.
- If there is no suitable longitudinal dataset, mark this objective as not yet validated rather than reporting simulated results as real predictive performance.

### Clinical-data integration

- Compare image-only and image-plus-clinical-data models using identical data splits.
- Goal: demonstrate a measurable improvement in a prespecified metric, such as at least a 3-percentage-point increase in macro-F1, if feasible and confirmed on held-out cases.
- Report negative or negligible findings honestly; clinical data may not improve the model.

### Prototype and reproducibility

- Aim for at least 90% successful completion of a defined set of interface tasks in structured testing.
- Aim for an average reviewer rating of at least 4 out of 5 if a suitable review procedure and participant sample are available.
- An illustrative inference goal is ≤ 5 seconds per image on documented hardware, excluding training and any time required for manual review. Measure rather than assume it.
- Every experiment should record the dataset version, data split, random seed, dependency versions, model configuration, and metrics.
- All data used for evaluation must be handled according to access and privacy requirements, and identifiable patient data must not be exposed in logs, screenshots, output files, or the user interface.

## 8. Evaluation definitions

Use these metrics for the tasks they actually measure:

- **Accuracy:** proportion of all evaluated classification cases predicted correctly.
- **Precision:** proportion of predicted-positive cases that are truly positive under the reference labels.
- **Recall/sensitivity:** proportion of actual positive cases correctly detected.
- **F1-score:** harmonic mean of precision and recall; use macro-F1 when each class should contribute equally to the summary.
- **Confusion matrix:** counts of correct and incorrect predictions by reference and predicted class.
- **Cohen’s Kappa:** agreement beyond chance between specified sets of categorical ratings; document precisely which raters or outputs are compared.
- **Dice coefficient:** overlap between a predicted segmentation mask and the reference mask.
- **Intersection over Union (IoU):** intersection area divided by union area for prediction and reference masks.
- **MAE/RMSE:** magnitude of error between predicted and observed values for a properly defined continuous progression target.

Metrics must be computed on held-out cases that were not used to train or select the model. Where possible, report confidence intervals and describe how uncertainty was estimated. Do not present training scores as final test performance.

## 9. Data integrity, validation, and reproducibility requirements

- Inspect the repository and data before deciding the final implementation plan.
- Do not invent or assume the availability of images, annotations, clinical measurements, follow-up dates, or expert labels.
- Keep a data inventory and state which files were actually found and usable.
- Separate training, validation, and test sets before augmentation and training. If patient/case identifiers are available, split by patient/case to prevent leakage.
- Keep the test set untouched until final evaluation. Do not repeatedly tune the system against the test set.
- Document the inclusion/exclusion policy, label taxonomy, missing-data handling, duplicate checks, preprocessing, class balance, and dataset split.
- Use fixed random seeds where applicable and save configuration files, logs, checkpoints, and metric reports.
- Report failure cases, not only visually successful examples.
- Do not download or use restricted data without permission or ignore dataset licensing.
- Follow institutional and applicable privacy/ethics requirements for secondary clinical data.

## 10. Scope boundaries and safety requirements

- The intended disease focus is localized periodontal disease/periodontitis. The thesis contains a definition entry that mentions dental caries as a primary disease detected by the model, but this conflicts with the title and scope, which delimit other oral conditions. Do not implement caries detection unless the researcher explicitly changes the scope and establishes suitable data and objectives.
- The thesis discusses bitewing, periapical, and panoramic radiographs in different sections. Do not assume all three are in the actual dataset. Inventory the data and confirm which modalities are in scope before building modality-specific processing logic.
- The thesis describes several clinical inputs, but actual availability of those fields is not established. Support only fields confirmed in the data dictionary.
- Do not call a generated image or hypothetical trajectory a medically reliable future forecast.
- Do not autonomously recommend surgery, medication, or a patient-specific treatment plan. Outputs should be framed as decision support for professional review.
- Make the model's limitations visible. If the input is outside the supported type or distribution, flag it instead of making a confident prediction.
- Never expose patient names, addresses, contact details, or other identifiers.

## 11. Important unresolved research decisions

Codex should surface these uncertainties rather than silently choosing an answer:

1. **Dataset and sample size:** Which exact dataset or datasets are available? How many patients/cases, images, labels, masks, and longitudinal pairs are included?
2. **Radiograph modalities:** Are the usable images bitewing, periapical, panoramic, or a specific subset? Are modalities to be handled separately?
3. **Disease taxonomy:** What exact classes and severity criteria will be used, and who defines or approves them?
4. **Localization labels:** Are bounding boxes, pixel masks, or only image-level labels available? Which anatomical region will be segmented?
5. **Clinical variables:** Which periodontal fields exist, how complete are they, and are they paired with the corresponding radiographs and time points?
6. **Progression target:** What exact structural change is to be predicted, in what units or categories, across what time horizon, and with what measurement calibration?
7. **Temporal model:** Is there enough longitudinal data to justify an LSTM or another time-series method? What is the baseline for comparison?
8. **Expert validation:** Which licensed dental experts will review labels and outputs, how will disagreements be handled, and what agreement measure is appropriate?
9. **Execution environment:** What framework, hardware, memory, and interface technology already exist in the repository?
10. **Numerical targets:** Are the provisional thresholds in this brief realistic for the actual dataset? They should be agreed before final testing and not confused with clinical standards.

## 12. Implementation instructions for Codex

When working in the code repository, follow this sequence:

1. **Inspect first.** Read the README, file structure, environment/dependency files, data directories, notebooks, scripts, and existing tests. Report what exists before making significant changes.
2. **Map the project to the thesis.** Identify which components already exist: image ingestion, preprocessing, classification, segmentation, clinical fusion, temporal prediction, visualization, evaluation, and interface.
3. **Create a data-readiness report.** State which inputs, labels, masks, and longitudinal pairs are actually present. Distinguish confirmed information from assumptions.
4. **Propose a staged implementation plan.** Prioritize a reproducible classification baseline, then segmentation, then clinical-data fusion, then progression prediction only if the data supports it, followed by interface integration and end-to-end testing.
5. **Implement modularly.** Keep data loading, preprocessing, models, evaluation, explainability, and UI logic separate enough to test and maintain.
6. **Add tests.** Include tests for data parsing, invalid inputs, missing fields, preprocessing shape/range, split leakage, metric calculations, checkpoint loading, and interface/API error cases as appropriate.
7. **Make the work reproducible.** Save configurations and document commands to prepare data, train, evaluate, and run the prototype.
8. **Report actual results only.** Show the measured outputs, test sample counts, data split, and known limitations. Mark unimplemented or unvalidated features clearly.
9. **Avoid unnecessary rewrites.** Preserve useful existing code and dependencies. Explain material architectural choices and large changes.
10. **Finish with a status summary.** List what is implemented, what was tested, results obtained, what remains blocked by missing data or expert validation, and how to reproduce the work.

Do not attempt to manufacture successful metrics. If a component cannot be validated because required data is missing, implement the appropriate data-validation check and report the blocker honestly.

## 13. Definition of done

The project is ready for a thesis demonstration when the following conditions are satisfied to the extent allowed by the actual data:

- [ ] A documented and anonymized dataset can be loaded reproducibly.
- [ ] The label taxonomy and available image modalities are explicit.
- [ ] Training, validation, and test partitions are created without patient/case leakage where grouping information is available.
- [ ] A classification baseline can be trained, evaluated, and reproduced.
- [ ] Classification metrics, class counts, and a confusion matrix are generated on a held-out test set.
- [ ] Segmentation is implemented and evaluated only if suitable reference masks exist.
- [ ] Heatmaps are clearly marked as model explanations, not ground-truth annotations.
- [ ] Clinical-data fusion is tested as a controlled comparison if suitable clinical data exists.
- [ ] Progression forecasting is validated against true follow-up reference values, or explicitly marked unvalidated if suitable longitudinal evidence is unavailable.
- [ ] The prototype displays supported outputs clearly and safely handles unsupported inputs and missing data.
- [ ] No personally identifying information is exposed.
- [ ] Instructions, dependency versions, configurations, and commands are documented.
- [ ] Final reporting distinguishes measured results, proposed targets, simulated outputs, assumptions, and limitations.

## 14. One-sentence project summary

**Build and rigorously evaluate an anonymized-data, AI-assisted periodontal assessment prototype that classifies disease, localizes affected structures, visualizes model reasoning, investigates the benefit of clinical variables, and validates future progression prediction only when appropriate longitudinal evidence is available—without presenting the prototype as a replacement for professional dental judgment.**
