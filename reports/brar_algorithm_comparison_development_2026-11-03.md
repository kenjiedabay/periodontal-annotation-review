# BRAR algorithm comparison: development results

Date: 2026-11-03  
Scope: image-only panoramic Level 1-3 prediction on the frozen BRAR development pool.

## Protocol

The comparison contains 839 Training and Validation records, allocated into the same stratified five folds (seed 42). All 149 Testing records were excluded before feature extraction and model evaluation. Patient independence is **UNVERIFIED**.

The end-to-end models use 384x768 grayscale panoramics repeated to three channels, ImageNet normalization, ImageNet-pretrained encoders, ordinal loss, AdamW, the same augmentation, and fixed final-epoch evaluation after 25 epochs. The ResNet-18 OOF predictions are the existing matched ordinal baseline.

SVM and XGBoost use the same 384x768 panoramics only to produce fixed 512-dimensional ImageNet ResNet-18 embeddings. The SVM receives training-fold-only standardization. XGBoost receives training-fold class-balanced sample weights. Their hyperparameters were fixed before the five-fold results; no feature or hyperparameter search used fold outcomes.

## Pooled out-of-fold results

| Pipeline | Accuracy | Macro-F1 | QWK | Ordinal MAE | Level 1 / 2 / 3 recall |
| --- | ---: | ---: | ---: | ---: | --- |
| Fine-tuned ordinal ResNet-18 | 0.6150 | 0.5897 | 0.4971 | 0.4064 | 0.6319 / 0.6492 / 0.5297 |
| Fine-tuned ordinal EfficientNet-B0 | **0.6400** | **0.6233** | **0.5592** | **0.3778** | **0.7083 / 0.6324 / 0.6119** |
| Frozen ResNet-18 embeddings + RBF SVM | 0.5352 | 0.5098 | 0.3773 | 0.5030 | 0.5694 / 0.5609 / 0.4566 |
| Frozen ResNet-18 embeddings + XGBoost | 0.5602 | 0.4872 | 0.3438 | 0.4601 | 0.3333 / 0.7080 / 0.3881 |

## Paired uncertainty and interpretation

EfficientNet-B0 minus ResNet-18 macro-F1 was +0.0336, with a 2,000-resample image-level paired-bootstrap 95% interval of [-0.0033, +0.0683]. EfficientNet is numerically better across pooled accuracy, macro-F1, QWK, and ordinal MAE, but this interval includes zero. It is therefore the leading development candidate, not a confirmed superior replacement.

SVM minus ResNet-18 macro-F1 was -0.0799, with a 95% interval of [-0.1213, -0.0369]. XGBoost minus ResNet-18 was -0.1025, with an interval of [-0.1471, -0.0572]. Both classical pipelines were lower than the fine-tuned ResNet-18 under this fixed-feature protocol.

SVM and XGBoost are hybrid pipelines, not CNN-free image models: a frozen ResNet-18 creates their input embeddings. They compare classifier families while retaining the same pretrained visual representation.

The result supports retaining ResNet-18 as the established baseline and carrying EfficientNet-B0 forward as the leading candidate. It does not support model selection on the historical Testing partition, deployment replacement, localized periodontal diagnosis, or treatment recommendation.

## Evidence files

- `models/brar_cv_ordinal/oof_predictions.csv`: matched ResNet-18 ordinal OOF baseline.
- `artifacts/brar-efficientnet-development-2026-11-03/paired_comparison.json`: paired ResNet-18 and EfficientNet-B0 result.
- `artifacts/brar-classical-development-2026-11-03/family_comparison.json`: paired ResNet-18, SVM, and XGBoost result.
- `artifacts/brar-efficientnet-development-2026-11-03/protocol.json` and `artifacts/brar-classical-development-2026-11-03/protocol.json`: frozen experiment settings and split hashes.
