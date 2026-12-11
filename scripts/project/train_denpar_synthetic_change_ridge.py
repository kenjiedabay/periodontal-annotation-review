#!/usr/bin/env python3
"""Train a paired-image baseline on DenPAR's synthetic bone-loss follow-ups.

This program learns only the procedural ``abs_delta_px`` target supplied with
the synthetic follow-up images.  It is an engineering demonstration, not a
model of clinical periodontal progression, untreated disease, or treatment
response.  The DenPAR Testing rows are deliberately excluded from fitting,
selection, and output predictions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_VERSION = "denpar-synthetic-paired-change-ridge-v1"
DATASET_STATUS = "SYNTHETIC_PSEUDO_LONGITUDINAL_NOT_CLINICALLY_VALIDATED"
TARGET_NAME = "simulated abs_delta_px"
FEATURE_SIZE = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("datasets/sources/denpar_periodontitis_longitudinal_synthetic"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts") / MODEL_VERSION,
        help="A new output directory; existing directories are never overwritten.",
    )
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_path(root: Path, value: str) -> Path:
    candidate = (root / value).resolve()
    if root.resolve() not in candidate.parents:
        raise ValueError(f"pair path escapes source directory: {value}")
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def load_pairs(root: Path) -> tuple[list[dict[str, str]], str]:
    pairs_path = root / "pairs.csv"
    if not pairs_path.is_file():
        raise FileNotFoundError(f"missing pairs.csv: {pairs_path}")
    with pairs_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {
        "pair_id", "baseline_id", "denpar_split", "baseline_file", "followup_file",
        "sev_from", "sev_to", "abs_delta_px", "ssim", "diff",
    }
    if not rows or set(rows[0]) != expected:
        raise ValueError("pairs.csv does not have the expected synthetic DenPAR schema")
    for row in rows:
        if row["denpar_split"] not in {"Training", "Validation", "Testing"}:
            raise ValueError(f"unknown DenPAR split: {row['denpar_split']}")
        if float(row["abs_delta_px"]) < 0:
            raise ValueError(f"negative simulated delta: {row['pair_id']}")
        source_path(root, row["baseline_file"])
        source_path(root, row["followup_file"])
    return rows, sha256_file(pairs_path)


def grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        resized = image.convert("L").resize((FEATURE_SIZE, FEATURE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def pair_features(root: Path, row: dict[str, str]) -> np.ndarray:
    """Fixed image-only features; manifest outcome fields are not features."""
    baseline = grayscale(source_path(root, row["baseline_file"]))
    followup = grayscale(source_path(root, row["followup_file"]))
    difference = np.abs(followup - baseline)
    signed = followup - baseline
    # Spatial pooling preserves a coarse map of where the synthetic edit occurred.
    pooled = difference.reshape(8, 8, 8, 8).mean(axis=(1, 3)).ravel()
    summary = np.array(
        [
            baseline.mean(), baseline.std(), followup.mean(), followup.std(),
            difference.mean(), difference.std(), np.quantile(difference, 0.90),
            np.quantile(difference, 0.99), signed.mean(), signed.std(),
        ],
        dtype=np.float32,
    )
    return np.concatenate((summary, pooled)).astype(np.float32)


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae_pixels": round(float(mean_absolute_error(target, prediction)), 4),
        "rmse_pixels": round(float(mean_squared_error(target, prediction) ** 0.5), 4),
    }


def records_for(rows: list[dict[str, str]], split: str) -> list[dict[str, str]]:
    return [row for row in rows if row["denpar_split"] == split]


def validate_partitioning(training: list[dict[str, str]], validation: list[dict[str, str]]) -> None:
    train_ids = {row["baseline_id"] for row in training}
    validation_ids = {row["baseline_id"] for row in validation}
    overlap = train_ids & validation_ids
    if overlap:
        raise ValueError(f"baseline leakage across Training and Validation: {sorted(overlap)[:5]}")
    if not training or not validation:
        raise ValueError("both Training and Validation rows are required")


def main() -> int:
    args = parse_args()
    if args.alpha <= 0:
        raise ValueError("--alpha must be positive")
    if args.output_dir.exists() and not args.dry_run:
        raise FileExistsError(f"refusing to overwrite output directory: {args.output_dir}")

    rows, pairs_sha256 = load_pairs(args.source_dir)
    training = records_for(rows, "Training")
    validation = records_for(rows, "Validation")
    testing = records_for(rows, "Testing")
    validate_partitioning(training, validation)
    if args.dry_run:
        print(json.dumps({
            "status": "PREFLIGHT_PASS",
            "model_status": "SYNTHETIC_DEMONSTRATION_ONLY",
            "training_pairs": len(training),
            "validation_pairs": len(validation),
            "testing_pairs_untouched": len(testing),
            "training_baselines": len({row['baseline_id'] for row in training}),
            "validation_baselines": len({row['baseline_id'] for row in validation}),
            "pairs_csv_sha256": pairs_sha256,
        }, indent=2))
        return 0

    train_features = np.stack([pair_features(args.source_dir, row) for row in training])
    validation_features = np.stack([pair_features(args.source_dir, row) for row in validation])
    train_target = np.asarray([float(row["abs_delta_px"]) for row in training], dtype=np.float32)
    validation_target = np.asarray([float(row["abs_delta_px"]) for row in validation], dtype=np.float32)

    model = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=args.alpha)),
    ])
    model.fit(train_features, train_target)
    prediction = model.predict(validation_features)
    constant_prediction = np.full(validation_target.shape, train_target.mean())

    args.output_dir.mkdir(parents=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    with (args.output_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "pair_id", "baseline_id", "baseline_file", "followup_file", "sev_from", "sev_to",
            "target_simulated_abs_delta_px", "predicted_simulated_abs_delta_px",
            "record_provenance", "evaluation_status",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, estimate in zip(validation, prediction):
            writer.writerow({
                "pair_id": row["pair_id"], "baseline_id": row["baseline_id"],
                "baseline_file": row["baseline_file"], "followup_file": row["followup_file"],
                "sev_from": row["sev_from"], "sev_to": row["sev_to"],
                "target_simulated_abs_delta_px": row["abs_delta_px"],
                "predicted_simulated_abs_delta_px": f"{float(estimate):.4f}",
                "record_provenance": "SYNTHETIC_PSEUDO_LONGITUDINAL",
                "evaluation_status": "SYNTHETIC_DEMONSTRATION_ONLY",
            })

    report: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_status": "SYNTHETIC_DEMONSTRATION_ONLY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_status": DATASET_STATUS,
        "source_pairs_csv_sha256": pairs_sha256,
        "task": "paired baseline/follow-up image regression of generated bone-level drop",
        "target": TARGET_NAME,
        "input": "one baseline image and its synthetic follow-up image",
        "feature_method": "64x64 grayscale difference statistics and 8x8 spatial pooled absolute-difference map",
        "model": {"type": "Ridge", "alpha": args.alpha},
        "partitioning": {
            "training": {"pairs": len(training), "unique_baselines": len({row['baseline_id'] for row in training})},
            "validation": {"pairs": len(validation), "unique_baselines": len({row['baseline_id'] for row in validation})},
            "testing": {"pairs": len(testing), "unique_baselines": len({row['baseline_id'] for row in testing}), "used": False},
            "grouping_key": "baseline_id",
        },
        "metrics": {
            "ridge_model": metrics(validation_target, prediction),
            "training_mean_baseline": metrics(validation_target, constant_prediction),
        },
        "interpretation": "Metrics quantify recovery of procedural synthetic edits only, not real periodontal progression.",
        "prohibited_uses": [
            "clinical progression prediction", "untreated disease forecasting", "treatment-response prediction",
            "clinical validation", "diagnosis", "prognosis", "treatment recommendation",
        ],
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
