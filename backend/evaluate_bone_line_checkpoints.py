"""Compare frozen-validation bone-line checkpoints with one metric implementation.

This is a Validation-only analysis tool.  It loads the frozen record IDs and
does not accept a Testing partition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from app.perio_kpt_landmarks.model import PerioLandmarkNet
from train_bone_lines import ROOT, SmallUNet, records
from train_bone_lines_v2 import LetterboxLines
from train_bone_lines_v3 import LineData


def frozen_validation(ids_path: Path) -> list[dict]:
    frozen = json.loads(ids_path.read_text(encoding="utf-8"))
    if set(frozen) != {"Training", "Validation"}:
        raise ValueError("ID file must contain exactly Training and Validation lists")
    current = records("Validation")
    by_id = {item["id"]: item for item in current}
    wanted = frozen["Validation"]
    missing = [item for item in wanted if item not in by_id]
    extra = sorted(set(by_id) - set(wanted))
    if missing or extra or len(wanted) != len(set(wanted)):
        raise ValueError({"missing": missing[:10], "extra": extra[:10], "frozen": len(wanted), "current": len(current)})
    return [by_id[item] for item in wanted]


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, size: int, thresholds: list[float]) -> tuple[dict, list[dict]]:
    cached = []
    with torch.inference_mode():
        for image, target, valid, *_ in loader:
            cached.append((model(image.to(device)).sigmoid().cpu(), target.bool(), valid.bool()))
    probability = torch.cat([row[0] for row in cached])
    truth = torch.cat([row[1] for row in cached])
    valid = torch.cat([row[2] for row in cached])
    radius = round(size * 6 / 256)
    kernel = 2 * radius + 1
    rows = []
    for threshold in thresholds:
        matched_pred = predicted = matched_truth = truth_count = 0
        prediction = (probability >= threshold) & valid
        near_truth = nn.functional.max_pool2d(truth.float(), kernel, 1, radius).bool()
        near_prediction = nn.functional.max_pool2d(prediction.float(), kernel, 1, radius).bool()
        matched_pred = (prediction & near_truth).sum().item()
        predicted = prediction.sum().item()
        matched_truth = (truth & near_prediction).sum().item()
        truth_count = truth.sum().item()
        precision = matched_pred / max(1, predicted)
        recall = matched_truth / max(1, truth_count)
        rows.append({"threshold": threshold, "precision": precision, "recall": recall,
                     "f1": 2 * precision * recall / max(1e-12, precision + recall)})
    chosen = max(rows, key=lambda row: row["f1"])
    pred_to_truth, truth_to_pred = [], []
    prediction = (probability >= chosen["threshold"]) & valid
    for predicted_mask, truth_mask in zip(prediction[:, 0].numpy(), truth[:, 0].numpy()):
        if predicted_mask.any() and truth_mask.any():
            pred_to_truth.extend(cv2.distanceTransform((~truth_mask).astype(np.uint8), cv2.DIST_L2, 5)[predicted_mask].tolist())
            truth_to_pred.extend(cv2.distanceTransform((~predicted_mask).astype(np.uint8), cv2.DIST_L2, 5)[truth_mask].tolist())
    chosen.update({"tolerance_radius_px": radius, "pred_to_gt_mean_px": float(np.mean(pred_to_truth)),
                   "gt_to_pred_mean_px": float(np.mean(truth_to_pred)),
                   "pred_to_gt_normalized": float(np.mean(pred_to_truth)) / (size * np.sqrt(2)),
                   "gt_to_pred_normalized": float(np.mean(truth_to_pred)) / (size * np.sqrt(2))})
    return chosen, rows


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-ids", type=Path, default=ROOT / "artifacts/bone_line_record_ids.json")
    parser.add_argument("--v2-checkpoint", type=Path, default=ROOT / "models/bone_line_unet_256_v2_pilot/best.pt")
    parser.add_argument("--v3-checkpoint", type=Path, default=ROOT / "models/bone_line_resnet18_unet_384_v3_tol9/best.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.force_cpu else "cuda:0")
    items = frozen_validation(args.record_ids)
    thresholds = [round(value, 2) for value in np.arange(0.35, 0.91, 0.05)]
    experiments = {}
    for name, size, dataset, model_class, checkpoint_path in (
        ("v2", 256, LetterboxLines(items, 256), SmallUNet, args.v2_checkpoint),
        ("v3", 384, LineData(items), PerioLandmarkNet, args.v3_checkpoint),
    ):
        model = model_class() if name == "v2" else model_class(1)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        selected, grid = evaluate(model.to(device), DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0), device, size, thresholds)
        experiments[name] = {"checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
                             "input_size": size, "threshold_grid": thresholds, "selected_validation": selected,
                             "all_thresholds": grid}
    result = {"scope": "Validation only; frozen ID list required", "test_used": False,
              "record_ids": str(args.record_ids), "record_ids_sha256": sha256(args.record_ids),
              "validation_records": len(items), "experiments": experiments,
              "limitations": ["Threshold remains selected on Validation for each checkpoint.",
                              "This standardizes record IDs, metric implementation, normalized tolerance, and threshold grid; architecture and preprocessing remain different."]}
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
