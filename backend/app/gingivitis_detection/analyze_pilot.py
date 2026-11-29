from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import draw_bounding_boxes

from app.perio_kpt_landmarks.thermal import ThermalMonitor
from .dataset import CLASS_NAMES, GingivitisDetectionDataset, collate_detection
from .metrics import box_iou, detection_metrics
from .model import create_model


def image_f1(sample: dict, threshold: float) -> float:
    keep = sample["pred_scores"] >= threshold
    pred_boxes, pred_labels = sample["pred_boxes"][keep], sample["pred_labels"][keep]
    gt_boxes, gt_labels = sample["gt_boxes"], sample["gt_labels"]
    pairs = []
    ious = box_iou(gt_boxes, pred_boxes)
    for gi in range(len(gt_boxes)):
        for pi in range(len(pred_boxes)):
            if int(gt_labels[gi]) == int(pred_labels[pi]) and float(ious[gi, pi]) >= 0.5:
                pairs.append((float(ious[gi, pi]), gi, pi))
    used_g, used_p = set(), set()
    for _, gi, pi in sorted(pairs, reverse=True):
        if gi not in used_g and pi not in used_p: used_g.add(gi); used_p.add(pi)
    tp, fp, fn = len(used_g), len(pred_boxes) - len(used_p), len(gt_boxes) - len(used_g)
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def overlay(image: torch.Tensor, sample: dict, threshold: float, output: Path) -> None:
    base = (image * 255).clamp(0, 255).byte()
    gt_labels = [f"GT {CLASS_NAMES[int(label)]}" for label in sample["gt_labels"]]
    rendered = draw_bounding_boxes(base, sample["gt_boxes"], gt_labels, colors="lime", width=3, font_size=18)
    keep = sample["pred_scores"] >= threshold
    pred_labels = [f"P {CLASS_NAMES[int(label)]} {float(score):.2f}" for label, score in zip(sample["pred_labels"][keep], sample["pred_scores"][keep])]
    if pred_labels:
        rendered = draw_bounding_boxes(rendered, sample["pred_boxes"][keep], pred_labels, colors="red", width=2, font_size=16)
    output.parent.mkdir(parents=True, exist_ok=True); to_pil_image(rendered).save(output)


def run(args):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required for validation inference")
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = create_model(False, config["min_size"], config["max_size"])
    model.load_state_dict(payload["model_state"], strict=True); model.cuda().eval()
    dataset = GingivitisDetectionDataset(args.dataset, "Validation", config.get("decode_max_side", 1024))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_detection,
                        pin_memory=True, persistent_workers=True)
    monitor = ThermalMonitor(output / "gpu_telemetry.csv", 72, 65, 78, 30, 2); monitor.start()
    samples, images, started = [], [], time.perf_counter()
    try:
        with torch.no_grad():
            for batch_images, targets in loader:
                if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
                predictions = model([image.cuda(non_blocking=True) for image in batch_images])
                for image, target, prediction in zip(batch_images, targets, predictions):
                    samples.append({"source_id": target["source_id"], "gt_boxes": target["boxes"].cpu(),
                                    "gt_labels": target["labels"].cpu(), "pred_boxes": prediction["boxes"].cpu(),
                                    "pred_labels": prediction["labels"].cpu(), "pred_scores": prediction["scores"].cpu()})
                    images.append(image.cpu())
    finally:
        monitor.close()
    thresholds = [round(value, 2) for value in np.arange(0.05, 0.81, 0.05)]
    sweep = []
    for threshold in thresholds:
        metrics = detection_metrics(samples, score_threshold=threshold)
        sweep.append({"threshold": threshold, "macro_f1": metrics["macro_f1"], "map50": metrics["map50"],
                      "map50_95": metrics["map50_95"], "per_class": metrics["per_class"]})
    selected = max(sweep, key=lambda row: (row["macro_f1"], row["map50_95"]))
    final_metrics = detection_metrics(samples, score_threshold=selected["threshold"])
    per_class_thresholds = {}
    for class_id in range(1, 6):
        best = max(sweep, key=lambda row: row["per_class"][str(class_id)]["f1"])
        per_class_thresholds[str(class_id)] = {"class_name": CLASS_NAMES[class_id], "threshold": best["threshold"],
                                               **best["per_class"][str(class_id)]}
    ranked = sorted([(image_f1(sample, selected["threshold"]), index) for index, sample in enumerate(samples)])
    chosen = {"worst": ranked[:3], "typical": ranked[len(ranked)//2-1:len(ranked)//2+2], "best": ranked[-3:]}
    overlay_manifest = []
    for category, entries in chosen.items():
        for score, index in entries:
            destination = output / "overlays" / f"{category}_{samples[index]['source_id']}_f1_{score:.3f}.jpg"
            overlay(images[index], samples[index], selected["threshold"], destination)
            overlay_manifest.append({"category": category, "source_id": samples[index]["source_id"],
                                     "image_f1": score, "path": str(destination)})
    report = {"scope": "validation-only no-training analysis", "checkpoint": str(args.checkpoint.resolve()),
              "checkpoint_epoch": payload["epoch"], "validation_images": len(dataset), "test_split_used": False,
              "threshold_sweep": sweep, "selected_global_threshold": selected["threshold"],
              "selected_metrics": final_metrics, "per_class_optimal_thresholds_descriptive": per_class_thresholds,
              "overlays": overlay_manifest, "thermal": {"max_temperature_c": monitor.maximum_temperature,
              "max_vram_mib": monitor.maximum_memory_mib, "events": monitor.events},
              "runtime_seconds": time.perf_counter() - started,
              "interpretation": "Thresholds are calibrated on Validation only and must be locked before any Test evaluation."}
    (output / "analysis_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_threshold": selected["threshold"], "metrics": final_metrics,
                      "per_class_thresholds": per_class_thresholds, "thermal": report["thermal"],
                      "runtime_seconds": report["runtime_seconds"]}, indent=2))


def parser():
    root = Path(__file__).resolve().parents[3]; p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=root / "dataset/gingivitis_clean_v1/cleaned/Dataset")
    p.add_argument("--checkpoint", type=Path, default=root / "artifacts/gingivitis-detection/pilot-20260930-01/best.pt")
    p.add_argument("--output", type=Path, required=True); return p


if __name__ == "__main__": run(parser().parse_args())
