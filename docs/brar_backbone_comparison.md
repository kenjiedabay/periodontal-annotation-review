# BRAR backbone comparison

The first stage compares ResNet-18, EfficientNet-B0, and DenseNet-121 using the current panoramic ordinal recipe. Existing checkpoints and inference remain unchanged. The new entry point is `scripts/brar/compare_backbones.py`.

## Frozen comparison settings

- Image-only Level 1–3 prediction; 384×768 grayscale repeated into three channels, existing normalization and augmentation.
- ImageNet pretrained encoders; the same 128-unit ReLU/dropout classification head and two ordinal logits.
- Existing ordinal BCE weighting, AdamW at 0.0001, weight decay 0.0001, cosine scheduling, batch size eight.
- Development pool: 690 Training plus 149 Validation records. Stratified five-fold allocation with split seed 42; model/augmentation seed 42 plus zero-based fold number, reset for each architecture.
- Fixed final epoch, matching the existing CV procedure. No validation checkpoint selection. All models use the same fold membership and epoch budget.
- Testing rows are removed before image loading. Patient independence remains UNVERIFIED. Historical Testing has already been exposed and is not an independent final test.
- GPU guard retained: pause 72 C, resume 65 C, abort 78 C; 0.05-second batch delay.

## First stage

From the repository root:

```powershell
& backend/.venv/Scripts/python.exe -u scripts/brar/compare_backbones.py --out-dir artifacts/brar-backbone-pilot-2026-11-02-run1
```

Defaults run one epoch on the first of the five folds for each backbone. This is a feasibility pilot, not an accuracy winner selection. Check memory use, finite predictions and successful training of all three models. Do not compare these scores to historical 25-epoch results.

Each run saves its checkpoint, predictions, macro-F1, accuracy, quadratic weighted kappa, ordinal MAE, and per-level recall. Shared outputs include the source/manifest hashes, exact fold membership, comparison CSV, completion marker, and GPU telemetry. Output directories must be empty; failed attempts are retained.

## Subsequent full comparison

Use a new output directory with `--epochs 25 --fold-count 5` after the pilot is successful. Rank by pooled development OOF macro-F1; report paired image-bootstrap uncertainty, other metrics, and runtime. Multiple matched seeds are needed to assess training variability; the present runner implements the initial seed schedule only. A single development comparison does not establish clinical generalization or justify replacement of the deployed model.

Only the shared model factory and its caller were extended; default ResNet-18 construction and checkpoint key layout are retained. The original trainer CLI remains unchanged. The comparison runner never evaluates Testing.

## Classical algorithm comparison

`scripts/brar/compare_classical.py` compares an RBF SVM and XGBoost on the same five development folds. Both receive the same fixed 512-dimensional ImageNet ResNet-18 embeddings extracted from the same 384x768 images. Testing is excluded before feature extraction. Scaling for SVM is learned within each training fold; XGBoost receives fold-local balanced sample weights. Settings are fixed without searching fold outcomes.

These are hybrid frozen-CNN-feature pipelines. They test different classifiers, but they are not CNN-free image pipelines because the fixed feature extractor is ResNet-18. This distinction must be stated in the thesis.

```powershell
& backend/.venv/Scripts/python.exe -m pip install -r scripts/brar/requirements_classical.txt
& backend/.venv/Scripts/python.exe -u scripts/brar/compare_classical.py --out-dir artifacts/brar-classical-development-2026-11-03
& backend/.venv/Scripts/python.exe -u scripts/brar/evaluate_family_comparison.py
```

The family evaluator pairs all 839 development OOF predictions with the existing 25-epoch ordinal ResNet-18 baseline. It reports pooled metrics, image-level bootstrap intervals, and paired macro-F1 differences. This paired analysis does not establish patient-level uncertainty because BRAR patient grouping is unavailable.

### Completed development results, 2026-11-03

All 839 development images were paired exactly; 149 Testing images were excluded.

| Pipeline | Accuracy | Macro-F1 | QWK | Ordinal MAE |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned ordinal ResNet-18 CNN | 0.6150 | 0.5897 | 0.4971 | 0.4064 |
| Frozen ResNet-18 features + RBF SVM | 0.5352 | 0.5098 | 0.3773 | 0.5030 |
| Frozen ResNet-18 features + XGBoost | 0.5602 | 0.4872 | 0.3438 | 0.4601 |

The paired macro-F1 difference relative to ResNet-18 was -0.0799 for SVM, with an image-bootstrap 95% interval of [-0.1213, -0.0369], and -0.1025 for XGBoost, with an interval of [-0.1471, -0.0572]. Under this fixed-feature protocol, neither classical classifier improved on the fine-tuned CNN. XGBoost had higher accuracy and lower ordinal MAE than SVM, while SVM had higher macro-F1 and more balanced per-level recall. These are development results and do not authorize Testing evaluation or deployment replacement.

## Completed end-to-end CNN comparison

The five-fold 25-epoch EfficientNet-B0 comparison completed on the same 839 development images. Its pooled accuracy, macro-F1, QWK, and ordinal MAE were 0.6400, 0.6233, 0.5592, and 0.3778 respectively, compared with ResNet-18 values of 0.6150, 0.5897, 0.4971, and 0.4064. EfficientNet-B0 minus ResNet-18 macro-F1 was +0.0336, with a 2,000-resample paired image-bootstrap 95% interval of [-0.0033, +0.0683]. The interval includes zero, so EfficientNet-B0 is the leading development candidate but is not a confirmed replacement. The consolidated four-method report is `reports/brar_algorithm_comparison_development_2026-11-03.md`.
