#!/usr/bin/env python3
"""Train a synthetic-only baseline for simulated 60-month RBL trajectories.

This is a software/prototype demonstration. Its labels, inputs, and validation
rows are all synthetic; its metrics are not clinical progression performance.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


MODEL_VERSION = "synthetic-progression-ridge-v1"
EXPECTED_SOURCE_STATUS = "SYNTHETIC_SIMULATION_NOT_CLINICALLY_VALIDATED"
FEATURE_COLUMNS = ("baseline_rbl_percent", "scenario")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("artifacts") / "synthetic-longitudinal-v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts") / MODEL_VERSION,
    )
    parser.add_argument("--seed", type=int, default=20261109)
    return parser.parse_args()


def load_source(source_dir: Path) -> tuple[list[dict[str, str]], dict]:
    manifest_path = source_dir / "manifest.json"
    records_path = source_dir / "synthetic_longitudinal_records.csv"
    if not manifest_path.is_file() or not records_path.is_file():
        raise FileNotFoundError("source directory must contain manifest.json and records CSV")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_status") != EXPECTED_SOURCE_STATUS:
        raise ValueError("source is not a recognised synthetic-only longitudinal dataset")
    with records_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row.get("record_provenance") != "SYNTHETIC_SIMULATION" for row in rows):
        raise ValueError("every source row must be tagged SYNTHETIC_SIMULATION")
    return rows, manifest


def make_examples(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    by_patient: dict[str, dict[int, dict[str, str]]] = {}
    for row in rows:
        by_patient.setdefault(row["synthetic_patient_id"], {})[int(row["time_months"])] = row

    examples: list[dict[str, object]] = []
    for patient_id, timepoints in sorted(by_patient.items()):
        baseline, future = timepoints.get(0), timepoints.get(60)
        if not baseline or not future or future["measurement_status"] != "SIMULATED":
            continue
        if baseline["measurement_status"] != "SIMULATED":
            raise ValueError(f"baseline is unavailable for {patient_id}")
        examples.append(
            {
                "synthetic_patient_id": patient_id,
                "baseline_rbl_percent": float(baseline["observed_rbl_percent"]),
                "scenario": baseline["scenario"],
                "target_rbl_percent_at_60_months": float(future["observed_rbl_percent"]),
            }
        )
    if len(examples) < 20:
        raise ValueError("fewer than 20 complete synthetic baseline/future pairs")
    return examples


def metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_percentage_points": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_percentage_points": round(
            float(mean_squared_error(y_true, y_pred) ** 0.5), 4
        ),
    }


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")
    rows, source_manifest = load_source(args.source_dir)
    examples = make_examples(rows)

    groups = np.array([str(row["synthetic_patient_id"]) for row in examples])
    feature_rows = [
        {column: row[column] for column in FEATURE_COLUMNS} for row in examples
    ]
    targets = np.array([row["target_rbl_percent_at_60_months"] for row in examples])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=args.seed)
    train_index, validation_index = next(splitter.split(feature_rows, targets, groups))

    model = Pipeline([("vectorizer", DictVectorizer()), ("ridge", Ridge(alpha=1.0))])
    train_features = [feature_rows[index] for index in train_index]
    validation_features = [feature_rows[index] for index in validation_index]
    model.fit(train_features, targets[train_index])
    validation_prediction = model.predict(validation_features)

    persistence_prediction = np.array(
        [feature_rows[index]["baseline_rbl_percent"] for index in validation_index],
        dtype=float,
    )
    mean_prediction = np.full(len(validation_index), targets[train_index].mean())

    args.output_dir.mkdir(parents=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    predictions_path = args.output_dir / "validation_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "synthetic_patient_id", "baseline_rbl_percent", "scenario",
            "target_rbl_percent_at_60_months", "predicted_rbl_percent_at_60_months",
            "record_provenance", "evaluation_status",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, prediction in zip(validation_index, validation_prediction):
            writer.writerow(
                {
                    **examples[index],
                    "predicted_rbl_percent_at_60_months": f"{prediction:.4f}",
                    "record_provenance": "SYNTHETIC_SIMULATION",
                    "evaluation_status": "SYNTHETIC_DEMONSTRATION_ONLY",
                }
            )

    report = {
        "model_version": MODEL_VERSION,
        "model_status": "SYNTHETIC_DEMONSTRATION_ONLY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_status": source_manifest["dataset_status"],
        "source_generator_version": source_manifest["generator_version"],
        "input_features": list(FEATURE_COLUMNS),
        "target": "simulated observed RBL percent at 60 months",
        "complete_synthetic_patient_pairs": len(examples),
        "train_patients": len(train_index),
        "synthetic_validation_patients": len(validation_index),
        "patient_level_split": True,
        "random_seed": args.seed,
        "metrics": {
            "ridge_model": metric_summary(targets[validation_index], validation_prediction),
            "persistence_baseline": metric_summary(
                targets[validation_index], persistence_prediction
            ),
            "training_mean_baseline": metric_summary(
                targets[validation_index], mean_prediction
            ),
        },
        "interpretation": (
            "These metrics measure reconstruction of labels generated by a known "
            "simulation process. They are not clinical progression-prediction metrics."
        ),
        "prohibited_uses": [
            "clinical prediction", "clinical validation", "real-patient prognosis",
            "final model selection", "deployment on real patient records",
        ],
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["metrics"], indent=2))
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
