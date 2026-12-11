#!/usr/bin/env python3
"""Audit Validation-only outputs from the synthetic DenPAR change baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import mean_absolute_error, mean_squared_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction-dir", type=Path,
        default=Path("artifacts/denpar-synthetic-paired-change-ridge-v1"),
    )
    parser.add_argument(
        "--source-dir", type=Path,
        default=Path("datasets/sources/denpar_periodontitis_longitudinal_synthetic"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/denpar-synthetic-paired-change-ridge-v1-validation-audit"),
    )
    return parser.parse_args()


def metric_summary(rows: list[dict[str, str]]) -> dict[str, float | int]:
    target = np.asarray([float(row["target_simulated_abs_delta_px"]) for row in rows])
    prediction = np.asarray([float(row["predicted_simulated_abs_delta_px"]) for row in rows])
    error = prediction - target
    return {
        "n": len(rows),
        "target_mean_pixels": round(float(target.mean()), 4),
        "prediction_mean_pixels": round(float(prediction.mean()), 4),
        "mean_signed_error_pixels": round(float(error.mean()), 4),
        "mae_pixels": round(float(mean_absolute_error(target, prediction)), 4),
        "rmse_pixels": round(float(mean_squared_error(target, prediction) ** 0.5), 4),
    }


def resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    return path


def contact_sheet(rows: list[dict[str, str]], root: Path, destination: Path) -> None:
    selected = rows[:6]
    width, height, banner = 768, 192, 34
    canvas = Image.new("RGB", (width, len(selected) * (height + banner)), "white")
    draw = ImageDraw.Draw(canvas)
    for number, row in enumerate(selected):
        top = number * (height + banner)
        with Image.open(resolve(root, row["baseline_file"])) as image:
            baseline = image.convert("L").resize((width // 2, height))
        with Image.open(resolve(root, row["followup_file"])) as image:
            followup = image.convert("L").resize((width // 2, height))
        canvas.paste(baseline.convert("RGB"), (0, top + banner))
        canvas.paste(followup.convert("RGB"), (width // 2, top + banner))
        draw.rectangle((0, top, width, top + banner), fill="#182530")
        draw.text(
            (6, top + 9),
            f"pair {row['pair_id']} | target {float(row['target_simulated_abs_delta_px']):.1f}px | "
            f"prediction {float(row['predicted_simulated_abs_delta_px']):.1f}px | "
            f"absolute error {float(row['absolute_error_pixels']):.1f}px | baseline / synthetic follow-up",
            fill="white",
        )
    canvas.save(destination)


def main() -> int:
    args = parse_args()
    prediction_path = args.prediction_dir / "validation_predictions.csv"
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output_dir}")
    with prediction_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row["evaluation_status"] != "SYNTHETIC_DEMONSTRATION_ONLY" for row in rows):
        raise ValueError("expected synthetic-demonstration-only Validation predictions")
    for row in rows:
        row["transition"] = f"{row['sev_from']} -> {row['sev_to']}"
        row["absolute_error_pixels"] = f"{abs(float(row['predicted_simulated_abs_delta_px']) - float(row['target_simulated_abs_delta_px'])):.4f}"
    ordered = sorted(rows, key=lambda row: float(row["absolute_error_pixels"]), reverse=True)
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["transition"], []).append(row)
    report = {
        "scope": "Validation only; no Testing row is loaded or reported.",
        "status": "SYNTHETIC_DEMONSTRATION_ONLY",
        "overall": metric_summary(rows),
        "by_synthetic_transition": {name: metric_summary(group) for name, group in sorted(groups.items())},
        "worst_case_count": min(12, len(ordered)),
        "interpretation": "Errors concern recovery of generated edits, not observed periodontal change.",
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = tuple(ordered[0])
    with (args.output_dir / "worst_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ordered[:12])
    contact_sheet(ordered, args.source_dir, args.output_dir / "worst_predictions_contact_sheet.png")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
