"""Profile detector-versus-annotation box error on frozen Validation data.

This read-only development audit supplies a pre-specified jitter magnitude for
the classifier crop experiment.  It never opens Test data or changes labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .connected_error_audit import greedy_iou_matches, validate_validation_manifest
from .dataset import collate_detection
from .two_stage import GingivaRegionDetectionDataset, create_region_detector


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {str(level): float(np.quantile(array, level)) for level in (.05, .25, .5, .75, .9, .95)}


@torch.no_grad()
def run(args: argparse.Namespace) -> dict:
    if args.split != "Validation":
        raise ValueError("This audit is restricted to frozen Validation data")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset, manifest = args.dataset.resolve(), args.split_manifest.resolve()
    manifest_sha256 = validate_validation_manifest(dataset, manifest)
    payload = torch.load(args.detector_checkpoint, map_location="cpu", weights_only=False)
    if payload.get("config", {}).get("test_split_used") is not False:
        raise ValueError("Detector checkpoint is not certified as Test-free")
    detector = create_region_detector(False, 512, 768)
    detector.load_state_dict(payload["model_state"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector.to(device).eval()
    loader = DataLoader(GingivaRegionDetectionDataset(dataset, "Validation"), batch_size=1,
                        shuffle=False, num_workers=args.workers, collate_fn=collate_detection,
                        pin_memory=device.type == "cuda")
    rows: list[dict[str, float | str]] = []
    for images, targets in loader:
        image, target = images[0], targets[0]
        prediction = detector([image.to(device)])[0]
        keep = prediction["scores"].detach().cpu() >= args.region_threshold
        predicted = prediction["boxes"].detach().cpu()[keep]
        for gt_index, pred_index, iou in greedy_iou_matches(target["boxes"].cpu(), predicted, args.minimum_iou):
            gt, proposed = target["boxes"][gt_index].cpu(), predicted[pred_index]
            gt_width, gt_height = float(gt[2]-gt[0]), float(gt[3]-gt[1])
            gt_center_x, gt_center_y = float((gt[0]+gt[2])/2), float((gt[1]+gt[3])/2)
            predicted_center_x, predicted_center_y = float((proposed[0]+proposed[2])/2), float((proposed[1]+proposed[3])/2)
            rows.append({
                "source_id": target["source_id"], "iou": float(iou),
                "center_dx_by_gt_width": (predicted_center_x-gt_center_x)/gt_width,
                "center_dy_by_gt_height": (predicted_center_y-gt_center_y)/gt_height,
                "width_scale": float((proposed[2]-proposed[0])/gt_width),
                "height_scale": float((proposed[3]-proposed[1])/gt_height),
            })
    with (output / "matched_box_error_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["source_id"])
        writer.writeheader(); writer.writerows(rows)
    absolute_x = [abs(float(row["center_dx_by_gt_width"])) for row in rows]
    absolute_y = [abs(float(row["center_dy_by_gt_height"])) for row in rows]
    scale_error = [max(abs(float(row["width_scale"])-1), abs(float(row["height_scale"])-1)) for row in rows]
    report = {
        "status": "completed", "evaluation_split": "Validation", "test_split_used": False,
        "source_labels_modified": False, "manifest_sha256": manifest_sha256,
        "detector_checkpoint": str(args.detector_checkpoint.resolve()), "detector_sha256": sha256(args.detector_checkpoint),
        "matching": {"minimum_iou": args.minimum_iou, "method": "descending_iou_one_to_one"},
        "region_threshold": args.region_threshold, "matched_regions": len(rows),
        "absolute_center_shift_relative_to_annotation_size": {"x": quantiles(absolute_x), "y": quantiles(absolute_y)},
        "maximum_absolute_width_or_height_scale_error": quantiles(scale_error),
        "notes": ["Use a fixed, predeclared magnitude chosen from this report before retraining.",
                  "Metrics describe localization differences, not clinical labels or diagnostic performance."],
    }
    (output / "box_error_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)); return report


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[3]
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    value.add_argument("--detector-checkpoint", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--split", choices=("Validation",), default="Validation")
    value.add_argument("--region-threshold", type=float, default=.80)
    value.add_argument("--minimum-iou", type=float, default=.50)
    value.add_argument("--workers", type=int, default=0)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
