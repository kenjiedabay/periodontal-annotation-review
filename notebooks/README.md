# Periodontal model training and evaluation notebook

`periodontal_model_training_and_evaluation.ipynb` is an evidence-first, read-only notebook for the thesis prototype *Predictive Modeling of Localized Periodontal Disease for Oral Assessment and Treatment Planning*.

## Execution order

Run the cells from top to bottom. The default mode:

1. discovers the repository from the notebook location or the current working directory;
2. prints privacy-safe environment information;
3. reads the existing readiness audit, manifests, reports, configurations, and source files;
4. summarizes the actual model components and their limitations;
5. plots historical logs only when a real history artifact is found; and
6. stops before any training or checkpoint mutation.

The notebook does not train models by default. Set `RUN_TRAINING = True` only after reviewing the original scripts and their data requirements; the notebook still does not replace or modify those scripts.

The verification section records source-backed training settings separately for the grayscale U-Net, Mask R-CNN, bone-line script versions, CEJ/apex heatmaps, Perio-KPT, gingivitis, and BRAR. It also prints the required results-provenance columns and run-specific reproducibility statuses. Values marked unverified are intentionally not inferred from defaults.

## Paths and requirements

The notebook uses repository-relative paths. Open it from VS Code, select the project Python environment, and install the existing dependencies from `backend/requirements.txt` if needed. Optional plotting uses `matplotlib`; optional image inspection uses Pillow and NumPy. PyTorch/torchvision are reported when installed but are not required for the audit-only cells.

The expected repository layout includes `backend/`, `models/`, `artifacts/`, `reports/`, `structural_analysis/`, `docs/`, and the source datasets or prepared manifests referenced by the reports. Missing external dataset symlinks are reported rather than replaced.

## Known limitations

- Structural masks, bone lines, CEJ/apex points, tooth instances, BRAR grades, and gingivitis labels are not interchangeable with expert-validated localized periodontitis labels.
- The readiness audit reports 650 project-local images, no expert-validated disease labels, unknown patient-level grouping, no verified paired periodontal clinical variables, and no eligible longitudinal evidence at its audit timestamp.
- The original DenPAR partitions have leakage history; use the documented remediation v2 manifests for experimental work. Its historical test is exposed rather than a pristine final holdout.
- The notebook does not claim that all saved checkpoints belong to one experiment or that all historical logs are available.
- Notebook execution has not been assumed to reproduce GPU training. The final audit report records the cells and environment actually checked.

## Final audit status

The final audit verifies one complete saved-metric recalculation: Mask R-CNN test aggregates over 200 images match the report, with zero difference for Dice/IoU/precision/recall and a floating-point difference of `2.22e-16` for mean matched-instance IoU. Other metrics remain report-reported because complete prediction and ground-truth pairs are unavailable or require unavailable task-specific dependencies.

Checkpoint-to-run identity is strongest for the Mask R-CNN full run and Perio-KPT gate-5 pilot, partial for bone-line, CEJ/apex, gingivitis, and BRAR. Split overlap is image/pixel-hash controlled in the cited manifests, but patient-level independence is unverified and historical Testing was exposed. No Chapter 4 draft was found; the project brief is not treated as a manuscript chapter.

