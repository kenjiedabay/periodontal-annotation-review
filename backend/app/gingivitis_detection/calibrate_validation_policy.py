"""Calibrate conservative gingivitis display thresholds from a Validation-only audit.

This utility never loads images, checkpoints, Training, or Test data.  It uses
the append-only CSV emitted by ``connected_error_audit`` to distinguish box
localization from MGI grading, and writes a separate policy proposal rather
than changing inference defaults.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def _number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    return None if value == "" else float(value)


def _detector_sweep(rows: list[dict[str, str]], thresholds: list[float]) -> list[dict]:
    ground_truth = sum(row["error_type"] != "unmatched_prediction" for row in rows)
    results = []
    for threshold in thresholds:
        kept = [row for row in rows if (_number(row, "region_confidence") or 0) >= threshold]
        matched = [row for row in kept if row["error_type"].startswith("matched_")]
        false_positive = sum(row["error_type"] == "unmatched_prediction" for row in kept)
        true_positive = len(matched)
        results.append({
            "threshold": threshold,
            "matched_regions": true_positive,
            "unmatched_predictions": false_positive,
            "precision": true_positive / max(1, true_positive + false_positive),
            "recall": true_positive / max(1, ground_truth),
        })
    return results


def _grade_sweep(rows: list[dict[str, str]], thresholds: list[float]) -> list[dict]:
    matched = [row for row in rows if row["error_type"].startswith("matched_")]
    results = []
    for threshold in thresholds:
        kept = [row for row in matched if (_number(row, "grade_confidence") or 0) >= threshold]
        correct = sum(row["error_type"] == "matched_correct_grade" for row in kept)
        errors = [int(row["grade_error"]) for row in kept]
        results.append({
            "threshold": threshold,
            "accepted_matched_regions": len(kept),
            "coverage_of_matched_regions": len(kept) / max(1, len(matched)),
            "exact_grade_accuracy": correct / max(1, len(kept)),
            "mean_absolute_grade_error": sum(errors) / len(errors) if errors else None,
        })
    return results


def run(args: argparse.Namespace) -> dict:
    audit_dir = args.audit_dir.resolve()
    report = json.loads((audit_dir / "audit_report.json").read_text(encoding="utf-8"))
    if report.get("evaluation_split") != "Validation" or report.get("test_split_used") is not False:
        raise ValueError("Calibration requires a certified Validation-only audit")
    baseline = float(report["region_threshold"])
    with (audit_dir / "region_error_rows.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    detector = _detector_sweep(rows, sorted({baseline, 0.85, 0.90, 0.95}))
    grades = _grade_sweep(rows, [0.50, 0.60, 0.70, 0.80, 0.90])
    matched = [row for row in rows if row["error_type"].startswith("matched_")]
    confusion = Counter((row["gt_label"], row["predicted_label"]) for row in matched)
    grade_policy = next((item for item in grades if item["exact_grade_accuracy"] >= args.minimum_grade_accuracy), None)
    result = {
        "status": "completed",
        "evaluation_split": "Validation",
        "test_split_used": False,
        "source_labels_modified": False,
        "model_weights_modified": False,
        "audit_directory": str(audit_dir),
        "audited_region_threshold": baseline,
        "detector_threshold_sweep": detector,
        "grade_threshold_sweep_matched_regions_only": grades,
        "matched_grade_confusion_counts": [
            {"true_label": truth, "predicted_label": prediction, "count": count}
            for (truth, prediction), count in sorted(confusion.items())
        ],
        "proposed_display_policy": {
            "region_threshold": baseline,
            "grade_threshold": grade_policy["threshold"] if grade_policy else None,
            "status": "not_promoted",
            "reason": (
                "No candidate grade-confidence threshold reached the prespecified exact-grade accuracy target "
                f"of {args.minimum_grade_accuracy:.2f} on IoU-matched Validation regions."
                if grade_policy is None else
                "Threshold is a Validation-only display proposal; promote only after a completed, checkpoint-selected classifier run."
            ),
        },
        "limitations": [
            "Detector sweep can only assess thresholds at or above the audited detector threshold.",
            "Grade sweep is conditional on IoU-matched Validation boxes and is not an image-level clinical accuracy estimate.",
            "Grad-CAM is not used as an accuracy signal or a threshold-selection input.",
        ],
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "validation_calibration_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--audit-dir", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--minimum-grade-accuracy", type=float, default=0.60)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
