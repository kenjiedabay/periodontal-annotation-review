"""Frozen-split YOLO experiment for class-agnostic gingival-region localization.

This is deliberately separate from the deployed two-stage MGI pipeline.  It
converts source MGI boxes 2..6 into one ``gingiva_region`` class, trains on
Training only, and reports the same IoU=0.5 Validation precision/recall/F1
threshold sweep used by the existing region detector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from .metrics import detection_metrics
from .train import validate_frozen_manifest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    """Use a hard link when possible, otherwise make an artifact-local copy."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def convert_label(source: Path, destination: Path) -> int:
    rows: list[str] = []
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"Unexpected YOLO label row in {source}: {line!r}")
        if int(values[0]) >= 2:  # source MGI0..4 are encoded as classes 2..6
            rows.append("0 " + " ".join(values[1:]))
    destination.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return len(rows)


def prepare_dataset(dataset: Path, derived: Path) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for split, yolo_split in (("Training", "train"), ("Validation", "val")):
        image_destination = derived / "images" / yolo_split
        label_destination = derived / "labels" / yolo_split
        image_destination.mkdir(parents=True, exist_ok=False)
        label_destination.mkdir(parents=True, exist_ok=False)
        images = sorted((dataset / split / "Images").glob("*.jpg"))
        total_regions = 0
        for image in images:
            label = dataset / split / "Labels" / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(label)
            link_or_copy(image, image_destination / image.name)
            total_regions += convert_label(label, label_destination / label.name)
        counts[split] = {"images": len(images), "regions": total_regions}
    return counts


def validation_samples(model, dataset: Path, imgsz: int) -> list[dict]:
    from PIL import Image

    images = sorted((dataset / "Validation" / "Images").glob("*.jpg"))
    results = model.predict(source=[str(path) for path in images], stream=True, conf=0.001,
                            iou=0.7, imgsz=imgsz, device=0, verbose=False)
    samples: list[dict] = []
    for image_path, result in zip(images, results):
        with Image.open(image_path) as image:
            width, height = image.size
        gt = []
        for line in (dataset / "Validation" / "Labels" / f"{image_path.stem}.txt").read_text(encoding="utf-8-sig").splitlines():
            values = line.split()
            if values and int(values[0]) >= 2:
                _, cx, cy, box_w, box_h = (float(value) for value in values)
                gt.append([(cx-box_w/2)*width, (cy-box_h/2)*height,
                           (cx+box_w/2)*width, (cy+box_h/2)*height])
        boxes = result.boxes
        samples.append({
            "source_id": image_path.stem,
            "gt_boxes": torch.tensor(gt, dtype=torch.float32).reshape(-1, 4),
            "gt_labels": torch.ones(len(gt), dtype=torch.long),
            "pred_boxes": boxes.xyxy.detach().cpu() if boxes is not None else torch.empty((0, 4)),
            "pred_scores": boxes.conf.detach().cpu() if boxes is not None else torch.empty(0),
            "pred_labels": torch.ones(len(boxes) if boxes is not None else 0, dtype=torch.long),
        })
    return samples


def threshold_sweep(samples: list[dict]) -> tuple[dict, list[dict]]:
    rows = []
    for threshold in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        metrics = detection_metrics(samples, class_ids=range(1, 2), score_threshold=threshold)
        rows.append({"threshold": threshold, **metrics})
    return max(rows, key=lambda row: (row["macro_f1"], row["per_class"]["1"]["precision"])), rows


def run(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing accidental CPU YOLO training")
    from ultralytics import YOLO

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    manifest_hash = validate_frozen_manifest(args.dataset, args.split_manifest)
    output.mkdir(parents=True)
    derived = output / "derived_yolo_dataset"
    counts = prepare_dataset(args.dataset, derived)
    data_yaml = output / "gingiva_region.yaml"
    data_yaml.write_text(
        "path: " + str(derived).replace("\\", "/") + "\n"
        "train: images/train\nval: images/val\n"
        "names:\n  0: gingiva_region\n", encoding="utf-8")
    config = {
        "architecture": args.model, "task": "class-agnostic gingival-region localization",
        "dataset": str(args.dataset.resolve()), "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": manifest_hash, "derived_dataset": str(derived),
        "source_label_mapping": "source classes 2..6 -> YOLO class 0; source classes <2 omitted",
        "training_counts": counts, "test_split_used": False, "source_labels_modified": False,
        "epochs": args.epochs, "patience": args.patience, "imgsz": args.imgsz, "batch": args.batch,
        "seed": args.seed,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    model = YOLO(args.model)
    model.train(data=str(data_yaml), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                batch=args.batch, device=0, workers=args.workers, seed=args.seed, deterministic=True,
                pretrained=True, project=str(output), name="training", exist_ok=False, plots=True,
                degrees=0.0, translate=0.05, scale=0.10, fliplr=0.5, hsv_h=0.0, hsv_s=0.05, hsv_v=0.05)
    best = output / "training" / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"YOLO did not produce {best}")
    selected_model = YOLO(str(best))
    samples = validation_samples(selected_model, args.dataset, args.imgsz)
    selected, sweep = threshold_sweep(samples)
    report = {
        "status": "completed", "checkpoint": str(best), "checkpoint_sha256": sha256(best),
        "selection": "highest Validation region F1 at IoU 0.5; ties favor precision",
        "best_validation_region_metrics": selected, "validation_threshold_sweep": sweep,
        "test_split_used": False, "source_labels_modified": False,
    }
    (output / "yolo_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[3]
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=root / "dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--model", default="yolo11n.pt")
    value.add_argument("--epochs", type=int, default=50)
    value.add_argument("--patience", type=int, default=5)
    value.add_argument("--imgsz", type=int, default=640)
    value.add_argument("--batch", type=int, default=8)
    value.add_argument("--workers", type=int, default=0)
    value.add_argument("--seed", type=int, default=42)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
