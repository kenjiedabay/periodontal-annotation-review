"""Paired development-only comparison of BRAR CNN, SVM, and XGBoost OOF predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[1, 2, 3], average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, pred, labels=[1, 2, 3], weights="quadratic")),
        "ordinal_mae": float(np.abs(y - pred).mean()),
        "recall_per_level": recall_score(y, pred, labels=[1, 2, 3], average=None, zero_division=0).tolist(),
    }


def interval(values: list[float]) -> list[float]:
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, default=Path("models/brar_cv_ordinal/oof_predictions.csv"))
    parser.add_argument("--classical", type=Path,
                        default=Path("artifacts/brar-classical-development-2026-11-03/oof_predictions.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/brar-classical-development-2026-11-03/family_comparison.json"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cnn = pd.read_csv(args.cnn).rename(columns={"file_name": "image_name", "y_pred": "resnet18_ordinal"})
    cnn["image_name"] = cnn.image_name.map(lambda value: Path(str(value)).name)
    cnn = cnn[["image_name", "y_true", "resnet18_ordinal"]]
    classical = pd.read_csv(args.classical)
    classical["image_name"] = classical.image_path.map(lambda value: Path(str(value)).name)
    wide = classical.pivot(index=["image_name", "y_true"], columns="method", values="y_pred").reset_index()
    paired = cnn.merge(wide, on=["image_name", "y_true"], how="inner", validate="one_to_one")
    if len(cnn) != 839 or len(wide) != 839 or len(paired) != 839:
        raise ValueError(f"Expected 839 unique paired development predictions; got CNN={len(cnn)}, "
                         f"classical={len(wide)}, paired={len(paired)}")
    methods = ["resnet18_ordinal", "rbf_svm", "xgboost"]
    y = paired.y_true.to_numpy(dtype=int)
    predictions = {name: paired[name].to_numpy(dtype=int) for name in methods}
    point = {name: metrics(y, pred) for name, pred in predictions.items()}

    rng = np.random.default_rng(args.seed)
    boot = {name: [] for name in methods}
    differences = {name: [] for name in methods[1:]}
    for _ in range(args.bootstrap):
        sample = rng.integers(0, len(y), len(y))
        scores = {name: f1_score(y[sample], pred[sample], labels=[1, 2, 3],
                                 average="macro", zero_division=0)
                  for name, pred in predictions.items()}
        for name, score in scores.items():
            boot[name].append(float(score))
        for name in methods[1:]:
            differences[name].append(float(scores[name] - scores["resnet18_ordinal"]))

    payload = {
        "status": "complete", "records": len(paired), "test_evaluated": False,
        "patient_independence": "UNVERIFIED", "bootstrap_resamples": args.bootstrap,
        "bootstrap_seed": args.seed, "point_metrics": point,
        "macro_f1_95_percentile_ci": {name: interval(values) for name, values in boot.items()},
        "paired_macro_f1_difference_vs_resnet18": {
            name: {"point_difference": point[name]["macro_f1"] - point["resnet18_ordinal"]["macro_f1"],
                   "95_percentile_ci": interval(values)}
            for name, values in differences.items()
        },
        "inputs": {str(args.cnn): digest(args.cnn), str(args.classical): digest(args.classical)},
        "interpretation": (
            "ResNet-18 is end-to-end fine-tuned for 25 epochs. SVM and XGBoost classify fixed "
            "ImageNet ResNet-18 embeddings. The comparison uses identical development images and folds, "
            "but the model-training procedures appropriately differ by algorithm family. Testing is excluded."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
