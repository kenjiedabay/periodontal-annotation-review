# Notebook evidence audit

Generated for `notebooks/periodontal_model_training_and_evaluation.ipynb` on 2026-10-18.

## Verified evidence sources

- `reports/data_readiness_gate/report.json`, `dataset_inventory.json`, and `readiness_manifest.json`: project-local inventory, DenPAR/BRAR summaries, label semantics, clinical-variable and longitudinal gates.
- `backend/train_tooth_localizer.py`: an independently trainable grayscale U-Net tooth-region localizer with resize, optional horizontal flip, normalization, BCE plus soft Dice loss, AdamW, seed 42, and best-validation-Dice checkpointing.
- `backend/train_bone_lines.py`, `backend/train_bone_lines_v2.py`, and `backend/train_bone_lines_v3.py`: image-level bone-line structural localization implementations and pilot configurations.
- `backend/train_denpar_landmarks.py`: image-level CEJ/apex heatmap baseline with 256px letterboxing, 8px matching tolerance, AdamW, and validation threshold selection.
- `models/`, `artifacts/denpar-bone-line/`, `artifacts/perio-kpt-landmarks/`, `artifacts/gingivitis-detection/`, `artifacts/denpar-pseudolabel/`, and `artifacts/brar-review-pilot-v1/`: saved checkpoints and reports discovered by the notebook.
- `docs/` and `CODEX_THESIS_PROJECT_BRIEF.md`: intended workflow and scope boundaries.

## Material discrepancies and missing evidence

- Repository-local source paths and the generated reports do not always use the same physical layout; the notebook reports missing paths instead of rewriting them.
- Some reports contain absolute paths. The notebook sanitizes displayed values to repository-relative paths and does not print patient filenames, ages, hashes, or private manifest entries.
- Historical training histories are heterogeneous. The notebook loads only JSON objects that actually contain a `history` list and labels them as historical; it does not infer curves from final scores.
- Checkpoints exist for several pilots, but a checkpoint alone does not prove the training data, patient independence, or final clinical validity.

## Claims intentionally blocked

No independently verified result is presented as localized periodontal disease classification, periodontal lesion segmentation, clinical diagnosis, treatment effectiveness, clinical-data fusion, or longitudinal progression forecasting. The readiness report marks those objectives BLOCKED or UNKNOWN because the required labels, paired variables, patient grouping, or follow-up targets are not established.

## Checks completed

- Notebook JSON and nbformat structure: checked after creation.
- Notebook code syntax: checked with Python `compile()` over all code cells.
- Referenced source files: checked by the notebook audit cell and the command-line validation below.
- Safe audit cells were executed successfully for repository detection, environment reporting, readiness-report loading, manifest existence, source excerpts, and artifact discovery.
- After the verification update, cells 2, 5, 7, 19, and 20 were executed successfully (runtime, readiness audit, manifests, training-procedure/provenance status, and results-provenance table). The pandas-dependent inventory cell and matplotlib-dependent history plotting remain environment-blocked or optional.
- The local environment has CPU-only PyTorch; `pandas`, `cv2`, and `matplotlib` are unavailable. The optional notebook inventory/plot cells therefore report those limitations rather than installing replacements.
- `nbformat`/`nbconvert` are unavailable, so full Jupyter execution was not claimed; direct JSON parsing and code-cell compilation were used instead.
- Full training: not run.
- GPU-dependent model execution: not claimed.

## Training-procedure verification update

The notebook now separately records source-backed settings for the tooth U-Net, Mask R-CNN ResNet-50 FPN, CEJ/apex baseline, Perio-KPT pilot, and versioned bone-line/gingivitis/BRAR experiments. It preserves uncertainty where settings are run-specific or where checkpoint-to-script identity is not established.

Verified examples include Mask R-CNN SGD (`lr=0.0025`, momentum `0.9`, weight decay `1e-4`), ReduceLROnPlateau (`mode=max`, factor `0.5`, patience `2`), batch size `1`, default `10` epochs, seed `42`, validation-Dice checkpoint selection, and Perio-KPT AdamW (`lr=3e-4`, weight decay `1e-4`), batch size `4`, 256px inputs, no augmentation, AMP, and CUDA-protected fold-0 pilot behavior. These are source/config values, not claims that a new run succeeded here.

The selected provenance paths include a Mask R-CNN test report, bone-line comparison report, Perio-KPT pilot report, gingivitis pilot report, and BRAR pilot manifest. They are labeled report-reported unless independently recalculated.

## Final reproducibility and Chapter 4 audit

### Checkpoint-to-run identity

- Mask R-CNN: the strongest available chain. The source script, final configuration, dataset-validation report, `reports/full_training_report.json`, checkpoint, checkpoint epoch 8, and test report are linked by the run directory. The external source-image identity and patient independence remain limited.
- Perio-KPT gate-5: strongly documented for the selected pilot. The pilot report records configuration, manifest SHA-256, checkpoint path, history, best epoch 9, and successful exact checkpoint reload. It is historical CUDA execution, not a rerun in this environment.
- Bone-line: partial. Versioned scripts, checkpoints, and reports exist, but every reported checkpoint cannot be mapped uniquely to one script/configuration/manifest chain.
- CEJ/apex: partial. Source script, checkpoint, and training history exist; a corresponding test report was not found, and the frozen manifest/checkpoint identity is not fully recorded.
- Gingivitis: partial. Run-specific configs, histories, checkpoints, and pilot report exist, but the exact source revision and independent metric recalculation are not established.
- BRAR: partial. Image-only and multimodal checkpoints, histories, and summaries exist; the exact frozen manifest hash is not linked from the result summary.

Selected artifact SHA-256 evidence: Mask R-CNN config `7496f363875bf18c2f2e8b8bb58a0ad5c3266b68dfdc38d09250f920aa54ffa5`, checkpoint `5190a3eb1e459076dc9a6c5b1269f53f20d2e630875012eba7458df5e5da62ac`, and test report `fdf7687f3c2599311a025e128c3e6cfe1b6aefbc62ab5042aa8d3d02c8e71738`; Perio-KPT gate-5 checkpoint `0eac7f3d74e9119f66592fe912397448a77de4b324e3b4960ef1c89a706cc13b`, matching the report's verified hash.

### Independent metric reproduction

The Mask R-CNN test report contains 200 per-image records and sufficient fields to reproduce the reported aggregate mean-per-image metrics using the same saved evaluation output. Recalculated values match exactly for Dice, IoU, precision, recall, matched instances, missed instances, and false-positive instances. Mean matched-instance IoU differs by `2.22e-16`, attributable to floating-point summation order.

Other results remain report-reported: their available artifacts do not provide both predictions and ground-truth labels in a form that can be independently recalculated here without changing the evaluation protocol. In particular, the CEJ/apex test report is absent; bone-line reports do not expose a complete prediction/ground-truth pair for recalculation; Perio-KPT JSONL/report evaluation requires its task loader and labels; and gingivitis/BRAR summaries do not provide a validated independent prediction-label table in this environment.

### Split integrity

The readiness audit reports zero group overlap and zero pixel-hash overlap across the remediation-v1 train/validation/historical-test manifests, but the status is PARTIAL because grouping is not verified patient identity. The remediation-v2 gate records required manifest hashes and explicitly states that historical Testing was exposed and cannot be treated as a pristine final test set. Patient-level independence therefore remains unverified.

### Chapter 4 consistency

No current Chapter 4 manuscript draft was found in the repository. `CODEX_THESIS_PROJECT_BRIEF.md` is project-scope guidance, not a Chapter 4 results chapter, so no numerical comparison was invented.

| Chapter 4 claim | Notebook value | Source artifact | Match status | Recommended correction |
|---|---|---|---|---|
| No current Chapter 4 draft located | Not available | Repository search excluding project brief | Not comparable | Provide the approved Chapter 4 draft for claim-level audit |

### Final execution record

- Passed: notebook JSON parsing and compilation of all code cells.
- Passed: repository/runtime, readiness, manifest, source-reference, checkpoint-chain, split-audit, Mask R-CNN recalculation, and provenance cells.
- Skipped/blocked: pandas inventory display, matplotlib history plots, OpenCV-dependent evaluation, full notebook execution through Jupyter (`nbformat`/`nbconvert` unavailable), and GPU-dependent model execution.
- Not run: all training and retraining. No original checkpoint, annotation, manifest, or training artifact was overwritten.

## Readiness assessment

The notebook can support a Chapter 4 methods/results narrative that is explicit about structural localization, pilot status, report provenance, and one independently reproduced Mask R-CNN aggregate evaluation. It cannot yet substantiate full end-to-end reproducibility, patient-independent generalization, localized periodontal disease classification, clinical validation, treatment effectiveness, or longitudinal progression prediction. A stronger audit requires the missing Chapter 4 draft, complete prediction/label pairs for each metric, immutable script/config/manifest hashes for each run, verified patient/case grouping, and an independent expert-labeled holdout.

