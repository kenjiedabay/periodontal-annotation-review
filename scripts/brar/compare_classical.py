"""Development-only BRAR comparison of SVM and XGBoost on fixed image embeddings."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[2]
IMAGE_ROOT = ROOT / "datasets/sources/brar/BRAR-anchored multimodal dataset"
MANIFEST = ROOT / "datasets/prepared/project_dataset/brar/brar_split_manifest.csv"
WEIGHT_HUB = ROOT / "artifacts/brar-backbone-weights/hub"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path]):
        self.paths = paths
        self.transform = T.Compose([
            T.Grayscale(3), T.Resize((384, 768)), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("L"))


def resolve_paths(rows: pd.DataFrame) -> list[Path]:
    index = {}
    for path in IMAGE_ROOT.rglob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            index[path.name.lower()] = path
            index[path.stem.lower()] = path
    output, missing = [], []
    for value in rows.image_path.astype(str):
        direct = IMAGE_ROOT / value
        key = Path(value).name.lower()
        path = direct if direct.exists() else index.get(key) or index.get(Path(key).stem)
        if path is None:
            missing.append(value)
        else:
            output.append(path)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} development images, e.g. {missing[:5]}")
    return output


def embeddings(rows: pd.DataFrame, cache: Path, batch_size: int) -> np.ndarray:
    names = rows.image_path.astype(str).to_numpy()
    if cache.exists():
        payload = np.load(cache)
        if payload["names"].tolist() == names.tolist():
            return payload["embeddings"]
    torch.hub.set_dir(str(WEIGHT_HUB))
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    loader = DataLoader(ImageDataset(resolve_paths(rows)), batch_size=batch_size, num_workers=0)
    output = []
    with torch.no_grad():
        for batch in loader:
            output.append(model(batch.to(device)).cpu().numpy())
    features = np.concatenate(output).astype(np.float32)
    np.savez_compressed(cache, names=names, embeddings=features)
    return features


def balanced_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=3)
    return len(labels) / (3 * counts[labels])


def metric_row(method: str, fold: int, y: np.ndarray, pred: np.ndarray, seconds: float) -> dict:
    return {
        "method": method, "fold": fold, "seconds": seconds,
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, pred, labels=[0, 1, 2], weights="quadratic")),
        "ordinal_mae": float(np.abs(y - pred).mean()),
        "recall_per_level": recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0).tolist(),
    }


def build_xgboost(seed: int):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise SystemExit("xgboost is required. Install scripts/brar/requirements_classical.txt") from error
    return XGBClassifier(
        objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        n_estimators=300, learning_rate=0.03, max_depth=3,
        min_child_weight=2, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, tree_method="hist", random_state=seed, n_jobs=-1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fold-count", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("Use a new empty output directory to preserve prior runs")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(MANIFEST)
    split = source.split.str.lower().replace({"training": "train", "validation": "val", "testing": "test"})
    development = source.loc[split.isin(["train", "val"])].reset_index(drop=True)
    excluded = int((split == "test").sum())
    if len(development) != 839 or excluded != 149:
        raise ValueError(f"Unexpected BRAR counts: development={len(development)}, Testing={excluded}")
    if development.image_path.duplicated().any():
        raise ValueError("Duplicate development image paths")
    y = development.level.to_numpy(dtype=int) - 1
    if not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Expected BRAR Levels 1-3")
    development.to_csv(args.out_dir / "development_manifest.csv", index=False)
    features = embeddings(development, args.out_dir / "frozen_resnet18_embeddings.npz", args.batch_size)

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(features, y))
    assignments = []
    for fold, (_, valid) in enumerate(folds, 1):
        assignments.extend({"image_path": development.iloc[i].image_path, "fold": fold} for i in valid)
    pd.DataFrame(assignments).to_csv(args.out_dir / "fold_assignments.csv", index=False)
    protocol = {
        "status": "development_comparison", "methods": ["rbf_svm", "xgboost"],
        "feature_extractor": "frozen ImageNet ResNet-18, 512-dimensional global-average-pooled embedding",
        "image_processing": "grayscale repeated to 3 channels; resize 384x768; ImageNet normalization",
        "folds": args.fold_count, "fold_seed": 42, "test_evaluated": False,
        "development_count": len(development), "excluded_test_count": excluded,
        "patient_independence": "UNVERIFIED", "manifest_sha256": sha256(MANIFEST),
        "feature_tuning": "fixed a priori settings; no search on fold outcomes",
        "interpretation": "Hybrid frozen-CNN-feature pipelines, not end-to-end CNN training and not CNN-free image pipelines.",
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    results, predictions = [], []
    for fold, (train, valid) in enumerate(folds[:args.fold_count], 1):
        methods = {
            "rbf_svm": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced")),
            "xgboost": build_xgboost(42 + fold - 1),
        }
        for name, model in methods.items():
            started = time.time()
            if name == "xgboost":
                model.fit(features[train], y[train], sample_weight=balanced_weights(y[train]))
            else:
                model.fit(features[train], y[train])
            pred = model.predict(features[valid]).astype(int)
            row = metric_row(name, fold, y[valid], pred, time.time() - started)
            results.append(row)
            predictions.extend({"method": name, "fold": fold,
                                "image_path": development.iloc[i].image_path,
                                "y_true": int(y[i] + 1), "y_pred": int(z + 1)}
                               for i, z in zip(valid, pred))
            print(json.dumps(row), flush=True)
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(args.out_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(args.out_dir / "oof_predictions.csv", index=False)
    summary = {}
    for name, group in result_frame.groupby("method"):
        summary[name] = {metric: {"mean": float(group[metric].mean()),
                                  "sd": float(group[metric].std(ddof=1)) if len(group) > 1 else None}
                         for metric in ["accuracy", "macro_f1", "qwk", "ordinal_mae", "seconds"]}
    payload = {"status": "complete", "test_evaluated": False, "summary": summary}
    (args.out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
