"""Validation-only fixed post-processing check for the frozen v3 bone-line model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from app.perio_kpt_landmarks.model import PerioLandmarkNet
from evaluate_bone_line_checkpoints import frozen_validation
from train_bone_lines import ROOT
from train_bone_lines_v3 import LineData


SIZE = 384
THRESHOLD = 0.65
RADIUS = 9


def clean_and_skeletonize(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    clean = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= 4:
            clean[labels == label] = 1
    result = np.zeros_like(clean)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    working = clean.copy()
    while cv2.countNonZero(working):
        opened = cv2.morphologyEx(working, cv2.MORPH_OPEN, element)
        result = cv2.bitwise_or(result, cv2.subtract(working, opened))
        working = cv2.erode(working, element)
    return result.astype(bool)


def score(prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict:
    near_truth = nn.functional.max_pool2d(torch.from_numpy(truth).float(), 2 * RADIUS + 1, 1, RADIUS).numpy().astype(bool)
    near_prediction = nn.functional.max_pool2d(torch.from_numpy(prediction).float(), 2 * RADIUS + 1, 1, RADIUS).numpy().astype(bool)
    pred = prediction & valid
    matched_pred = int((pred & near_truth).sum())
    predicted = int(pred.sum())
    matched_truth = int((truth & near_prediction).sum())
    reference = int(truth.sum())
    precision = matched_pred / max(1, predicted)
    recall = matched_truth / max(1, reference)
    p2g, g2p = [], []
    for p, t in zip(pred[:, 0], truth[:, 0]):
        if p.any() and t.any():
            p2g.extend(cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 5)[p].tolist())
            g2p.extend(cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5)[t].tolist())
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "pred_to_gt_mean_px": float(np.mean(p2g)), "gt_to_pred_mean_px": float(np.mean(g2p))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/bone_line_resnet18_unet_384_v3_tol9/best.pt")
    ap.add_argument("--record-ids", type=Path, default=ROOT / "artifacts/bone_line_record_ids.json")
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    model = PerioLandmarkNet(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    raw, truth_rows, valid_rows = [], [], []
    with torch.inference_mode():
        for image, target, valid, _ in DataLoader(LineData(frozen_validation(args.record_ids)), batch_size=2, shuffle=False, num_workers=0):
            raw.append((model(image.to(device)).sigmoid().cpu().numpy() >= THRESHOLD))
            truth_rows.append(target.numpy().astype(bool))
            valid_rows.append(valid.numpy().astype(bool))
    raw = np.concatenate(raw); truth = np.concatenate(truth_rows); valid = np.concatenate(valid_rows)
    candidate = np.stack([clean_and_skeletonize(row[0])[None] for row in raw])
    result = {"scope": "frozen Validation only", "test_used": False, "checkpoint": str(args.checkpoint),
              "threshold": THRESHOLD, "tolerance_radius_px": RADIUS, "records": int(len(raw)),
              "baseline_raw_mask": score(raw, truth, valid),
              "candidate_component_cleanup_and_skeleton": score(candidate, truth, valid),
              "limitations": ["One predeclared post-processing candidate; no threshold sweep.", "Not a clinical validation or model replacement."]}
    (args.output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
