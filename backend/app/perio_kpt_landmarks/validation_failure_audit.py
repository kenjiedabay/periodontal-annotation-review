"""Read-only, Validation-only failure audit for the deployed Perio-KPT landmark checkpoint.

This creates a technical report and a blinded dentist-review package.  It never
changes source labels, manifests, checkpoints, thresholds, or split membership.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .evaluation import decode_heatmaps
from .model import PerioLandmarkNet
from .schema import LANDMARK_NAMES, OBJECT_CLASS_NAMES, TOOTH_CLASSES
from .train import DEFAULT_MANIFEST, seed_everything
from .training_data import PerioCropDataset

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = ROOT / "artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt"
DEFAULT_OUTPUT = ROOT / "artifacts/perio-kpt-landmarks/validation-failure-audit-20261130"
PAIR_SPECS = {"cej_mesial_distal": (0, 3), "bone_mesial_distal": (1, 4),
              "root_endpoint_mesial_distal": (2, 5)}
COLLAPSE_PREDICTED_DISTANCE_PX = 5.0
COLLAPSE_MINIMUM_TARGET_DISTANCE_PX = 10.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value):
    """Convert NumPy scalars/arrays emitted by the loader into JSON values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _render(image: np.ndarray, points: np.ndarray, availability: np.ndarray, prediction: np.ndarray,
            destination: Path, *, show_prediction: bool) -> None:
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for index, visible in enumerate(availability):
        if not visible:
            continue
        x, y = (int(round(value)) for value in points[index])
        cv2.circle(canvas, (x, y), 4, (0, 220, 0), -1, cv2.LINE_AA)
        cv2.putText(canvas, LANDMARK_NAMES[index], (min(x + 4, 210), max(y - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, .30, (0, 220, 0), 1, cv2.LINE_AA)
        if show_prediction:
            px, py = (int(round(value)) for value in prediction[index])
            cv2.drawMarker(canvas, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), canvas):
        raise RuntimeError(f"Could not write overlay: {destination}")


def _collapse(availability: np.ndarray, points: np.ndarray, prediction: np.ndarray) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for name, (left, right) in PAIR_SPECS.items():
        if not (availability[left] and availability[right]):
            result[name] = {"eligible": False}
            continue
        target_distance = float(np.linalg.norm(points[left] - points[right]))
        predicted_distance = float(np.linalg.norm(prediction[left] - prediction[right]))
        result[name] = {
            "eligible": True,
            "target_distance_px": target_distance,
            "predicted_distance_px": predicted_distance,
            "collapsed": (predicted_distance < COLLAPSE_PREDICTED_DISTANCE_PX and
                          target_distance >= COLLAPSE_MINIMUM_TARGET_DISTANCE_PX),
        }
    return result


def _choose_cases(rows: list[dict], maximum: int) -> tuple[list[dict], dict[str, str]]:
    collapsed = [row for row in rows if any(v.get("collapsed") for v in row["collapse"].values())]
    ordered_collapsed = sorted(collapsed, key=lambda row: (-row["collapse_count"], -row["mean_error_px"]))
    ordered_errors = sorted(rows, key=lambda row: -row["mean_error_px"])
    typical = sorted(rows, key=lambda row: abs(row["mean_error_px"] - np.median([x["mean_error_px"] for x in rows])))
    selected: list[tuple[dict, str]] = []
    for candidates, reason, count in ((ordered_collapsed, "paired_landmark_collapse", 4),
                                      (ordered_errors, "high_landmark_error", 4),
                                      (typical, "typical_validation_case", 4)):
        for row in candidates:
            if len([x for x in selected if x[1] == reason]) >= count or any(x[0]["record_id"] == row["record_id"] for x in selected):
                continue
            selected.append((row, reason))
            if len(selected) >= maximum:
                break
    for row in ordered_errors:
        if len(selected) >= maximum:
            break
        if not any(x[0]["record_id"] == row["record_id"] for x in selected):
            selected.append((row, "additional_high_error"))
    rng = np.random.default_rng(20261130)
    order = rng.permutation(len(selected))
    blinded, key = [], {}
    for number, index in enumerate(order, 1):
        row, reason = selected[int(index)]
        case_id = f"KPT-VAL-{number:03d}"
        blinded.append({"case_id": case_id, "row": row})
        key[case_id] = {"record_id": row["record_id"], "selection_reason": reason,
                        "mean_error_px": row["mean_error_px"], "collapse": row["collapse"]}
    return blinded, key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--review-cases", type=int, default=12)
    args = parser.parse_args()
    checkpoint, output = args.checkpoint.resolve(), args.output.resolve()
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    if output.exists():
        parser.error(f"refusing to overwrite existing audit output: {output}")

    manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    fold = manifest["folds"][args.fold]
    validation_ids = list(fold["validation_image_ids"])
    holdout_ids = set(manifest["holdout_image_ids"])
    if set(validation_ids) & holdout_ids:
        raise RuntimeError("Validation selection intersects the frozen holdout")

    seed_everything(42)
    dataset = PerioCropDataset(DEFAULT_MANIFEST, validation_ids, 256, TOOTH_CLASSES)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = PerioLandmarkNet(len(LANDMARK_NAMES))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    errors: dict[str, list[float]] = defaultdict(list)
    collapse_totals: dict[str, dict[str, int]] = {name: {"eligible": 0, "collapsed": 0} for name in PAIR_SPECS}
    rows: list[dict] = []
    with torch.inference_mode():
        for batch in loader:
            probabilities = model(batch["image"].to(device)).sigmoid().cpu()
            prediction, confidence = decode_heatmaps(probabilities, batch["valid_content"])
            for item in range(len(batch["record_id"])):
                availability = batch["availability"][item].bool().numpy()
                points = batch["points"][item].numpy()
                predicted = prediction[item].numpy()
                visible_errors = {LANDMARK_NAMES[index]: float(np.linalg.norm(predicted[index] - points[index]))
                                  for index, visible in enumerate(availability) if visible}
                for name, value in visible_errors.items():
                    errors[name].append(value)
                collapse = _collapse(availability, points, predicted)
                for name, value in collapse.items():
                    if value["eligible"]:
                        collapse_totals[name]["eligible"] += 1
                        collapse_totals[name]["collapsed"] += int(value["collapsed"])
                rows.append({"record_id": str(batch["record_id"][item]), "class_id": int(batch["class_id"][item]),
                             "class_name": OBJECT_CLASS_NAMES[int(batch["class_id"][item])],
                             "image": (batch["image"][item, 0].numpy() * 255).clip(0, 255).astype(np.uint8),
                             "points": points, "prediction": predicted, "availability": availability,
                             "confidence": confidence[item].numpy(), "channel_errors_px": visible_errors,
                             "mean_error_px": float(np.mean(list(visible_errors.values()))), "collapse": collapse,
                             "collapse_count": sum(int(value.get("collapsed", False)) for value in collapse.values())})

    output.mkdir(parents=True)
    technical = output / "technical_overlays"
    review = output / "reviewer_bundle"
    selected, key = _choose_cases(rows, args.review_cases)
    review_rows = []
    for item in selected:
        row, case_id = item["row"], item["case_id"]
        _render(row["image"], row["points"], row["availability"], row["prediction"],
                technical / f"{case_id}.png", show_prediction=True)
        _render(row["image"], row["points"], row["availability"], row["prediction"],
                review / "images" / f"{case_id}.png", show_prediction=False)
        review_rows.append({"case_id": case_id, "image_quality": "", "root_type_consistent": "",
                            "cej_placement": "", "bone_level_placement": "", "root_endpoint_placement": "",
                            "any_landmark_uncertain": "", "not_assessable_reason": "", "suggested_correction": "", "comments": ""})
        row.pop("image")

    with (review / "review_form.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0]))
        writer.writeheader(); writer.writerows(review_rows)
    (review / "README.md").write_text(
        "# Blinded Perio-KPT landmark review\n\n"
        "Review the green source landmarks only; red predictions and selection reasons are intentionally withheld. "
        "Do not edit source labels. Use `review_form.csv` to record anatomical consistency, uncertainty, or proposed "
        "corrections. The included cases are Validation-only and this review establishes neither clinical accuracy nor "
        "permission to retrain.\n", encoding="utf-8")
    (output / "blinding_key.json").write_text(json.dumps(key, indent=2, default=_json_default), encoding="utf-8")
    serial_rows = [{name: value for name, value in row.items() if name not in {"points", "prediction", "availability", "confidence"}}
                   for row in rows]
    report = {"scope": "read-only fold-0 Validation audit; no training, threshold tuning, label changes, Test, or holdout use",
              "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "checkpoint_epoch": payload.get("completed_epoch", payload.get("epoch")),
              "manifest": str(DEFAULT_MANIFEST), "manifest_sha256": sha256(DEFAULT_MANIFEST), "fold": args.fold,
              "validation_image_count": len(validation_ids), "validation_record_count": len(rows), "holdout_predictions_scored": False,
              "collapse_definition": {"maximum_predicted_pair_distance_px": COLLAPSE_PREDICTED_DISTANCE_PX,
                                      "minimum_target_pair_distance_px": COLLAPSE_MINIMUM_TARGET_DISTANCE_PX},
              "collapse": {name: {**value, "rate": value["collapsed"] / value["eligible"] if value["eligible"] else None}
                           for name, value in collapse_totals.items()},
              "per_landmark_mean_error_px": {name: float(np.mean(values)) if values else None for name, values in errors.items()},
              "review_case_count": len(selected), "reviewer_bundle": str(review),
              "interpretation": "Technical evidence only. Label correctness and anatomical ambiguity require qualified blinded review.",
              "records": serial_rows}
    (output / "audit_report.json").write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps({"output": str(output), "validation_record_count": len(rows), "collapse": report["collapse"],
                      "review_case_count": len(selected)}, indent=2))


if __name__ == "__main__":
    main()
