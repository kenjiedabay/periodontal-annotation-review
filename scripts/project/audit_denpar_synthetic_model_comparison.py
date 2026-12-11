#!/usr/bin/env python3
"""Compare synthetic DenPAR Ridge and CNN Validation predictions only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ridge-dir", type=Path, default=Path("artifacts/denpar-synthetic-paired-change-ridge-v1"))
    parser.add_argument("--cnn-dir", type=Path, default=Path("artifacts/denpar-synthetic-paired-change-siamese-cnn-v5-gpu"))
    parser.add_argument("--source-dir", type=Path, default=Path("datasets/sources/denpar_periodontitis_longitudinal_synthetic"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/denpar-synthetic-ridge-vs-cnn-validation-audit-v1"))
    return parser.parse_args()


def load_predictions(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row.get("evaluation_status") != "SYNTHETIC_DEMONSTRATION_ONLY" for row in rows):
        raise ValueError(f"not a synthetic Validation prediction file: {path}")
    return {row["pair_id"]: row for row in rows}


def metric(rows: list[dict[str, str]], prediction_key: str) -> dict[str, float | int]:
    target = np.asarray([float(row["target_simulated_abs_delta_px"]) for row in rows])
    prediction = np.asarray([float(row[prediction_key]) for row in rows])
    error = prediction - target
    return {
        "n": len(rows),
        "mae_pixels": round(float(mean_absolute_error(target, prediction)), 4),
        "rmse_pixels": round(float(mean_squared_error(target, prediction) ** 0.5), 4),
        "mean_signed_error_pixels": round(float(error.mean()), 4),
    }


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output_dir}")
    ridge = load_predictions(args.ridge_dir / "validation_predictions.csv")
    cnn = load_predictions(args.cnn_dir / "validation_predictions.csv")
    if set(ridge) != set(cnn):
        raise ValueError("Ridge and CNN Validation pair IDs do not match")
    merged: list[dict[str, str]] = []
    for pair_id in sorted(ridge, key=int):
        left, right = ridge[pair_id], cnn[pair_id]
        if left["target_simulated_abs_delta_px"] != right["target_simulated_abs_delta_px"]:
            raise ValueError(f"target mismatch for pair {pair_id}")
        row = {
            "pair_id": pair_id,
            "baseline_id": left["baseline_id"], "sev_from": left["sev_from"], "sev_to": left["sev_to"],
            "transition": f"{left['sev_from']} -> {left['sev_to']}",
            "target_simulated_abs_delta_px": left["target_simulated_abs_delta_px"],
            "ridge_prediction_pixels": left["predicted_simulated_abs_delta_px"],
            "cnn_prediction_pixels": right["predicted_simulated_abs_delta_px"],
        }
        target = float(row["target_simulated_abs_delta_px"])
        row["ridge_absolute_error_pixels"] = f"{abs(float(row['ridge_prediction_pixels']) - target):.4f}"
        row["cnn_absolute_error_pixels"] = f"{abs(float(row['cnn_prediction_pixels']) - target):.4f}"
        row["cnn_minus_ridge_absolute_error_pixels"] = f"{float(row['cnn_absolute_error_pixels']) - float(row['ridge_absolute_error_pixels']):.4f}"
        merged.append(row)
    transitions = sorted({row["transition"] for row in merged})
    report = {
        "scope": "Validation only. Testing rows were not loaded.",
        "status": "SYNTHETIC_DEMONSTRATION_ONLY",
        "overall": {"ridge": metric(merged, "ridge_prediction_pixels"), "cnn": metric(merged, "cnn_prediction_pixels")},
        "by_synthetic_transition": {
            name: {"ridge": metric([row for row in merged if row["transition"] == name], "ridge_prediction_pixels"), "cnn": metric([row for row in merged if row["transition"] == name], "cnn_prediction_pixels")}
            for name in transitions
        },
        "head_to_head": {
            "cnn_lower_absolute_error_pairs": sum(float(row["cnn_minus_ridge_absolute_error_pixels"]) < 0 for row in merged),
            "ridge_lower_absolute_error_pairs": sum(float(row["cnn_minus_ridge_absolute_error_pixels"]) > 0 for row in merged),
            "ties": sum(float(row["cnn_minus_ridge_absolute_error_pixels"]) == 0 for row in merged),
        },
        "interpretation": "Both models recover generated edits in synthetic pairs only; no clinical claim is supported.",
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = tuple(merged[0])
    ordered = sorted(merged, key=lambda row: float(row["cnn_minus_ridge_absolute_error_pixels"]), reverse=True)
    with (args.output_dir / "cnn_worse_than_ridge.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ordered[:25])
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
