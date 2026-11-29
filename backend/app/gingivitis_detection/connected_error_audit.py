"""Audit connected two-stage MGI predictions on the frozen Validation split.

This is deliberately an evaluation utility, not a training entry point.  It
never loads Training or Test images and it leaves the frozen source labels
unchanged.  The CSV is intended for internal error review: it distinguishes
unmatched ground-truth regions, unmatched predictions, and matched regions
whose grade is right or wrong.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import collate_detection
from .metrics import box_iou
from .two_stage import GingivaRegionDetectionDataset, MGI_NAMES, OrdinalMGIClassifier, create_region_detector
from .two_stage_pilot import crop_predictions


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_validation_manifest(dataset: Path, manifest: Path) -> str:
    """Verify only the frozen Validation view; Test content is never opened."""
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["frozen_split"] == "Validation"]
    actual = {path.stem for path in (dataset / "Validation" / "Images").glob("*.jpg")}
    expected = {row["image_id"] for row in rows}
    if actual != expected:
        raise ValueError("Frozen Validation split mismatch")
    for row in rows:
        image_id = row["image_id"]
        if sha256(dataset / "Validation" / "Images" / f"{image_id}.jpg") != row["image_sha256"]:
            raise ValueError(f"Validation image hash mismatch: {image_id}")
        if sha256(dataset / "Validation" / "Labels" / f"{image_id}.txt") != row["label_sha256"]:
            raise ValueError(f"Validation label hash mismatch: {image_id}")
    return sha256(manifest)


def greedy_iou_matches(gt_boxes: torch.Tensor, predicted_boxes: torch.Tensor,
                       minimum_iou: float = 0.5) -> list[tuple[int, int, float]]:
    """One-to-one descending-IoU matching, identical to the metric convention."""
    candidates = []
    ious = box_iou(gt_boxes, predicted_boxes)
    for gt_index in range(len(gt_boxes)):
        for prediction_index in range(len(predicted_boxes)):
            score = float(ious[gt_index, prediction_index])
            if score >= minimum_iou:
                candidates.append((score, gt_index, prediction_index))
    used_gt: set[int] = set()
    used_predictions: set[int] = set()
    matches = []
    for score, gt_index, prediction_index in sorted(candidates, reverse=True):
        if gt_index not in used_gt and prediction_index not in used_predictions:
            used_gt.add(gt_index); used_predictions.add(prediction_index)
            matches.append((gt_index, prediction_index, score))
    return matches


def _box(values: torch.Tensor) -> str:
    return json.dumps([round(float(value), 3) for value in values.tolist()])


def _row(source_id: str, error_type: str, gt_grade: int | None, predicted_grade: int | None,
         localization_iou: float | None, region_confidence: float | None,
         grade_confidence: float | None, gt_box: torch.Tensor | None,
         predicted_box: torch.Tensor | None) -> dict:
    return {
        "source_id": source_id,
        "error_type": error_type,
        "gt_grade": "" if gt_grade is None else gt_grade,
        "gt_label": "" if gt_grade is None else MGI_NAMES[gt_grade],
        "predicted_grade": "" if predicted_grade is None else predicted_grade,
        "predicted_label": "" if predicted_grade is None else MGI_NAMES[predicted_grade],
        "grade_error": "" if gt_grade is None or predicted_grade is None else abs(gt_grade - predicted_grade),
        "localization_iou": "" if localization_iou is None else round(localization_iou, 6),
        "region_confidence": "" if region_confidence is None else round(region_confidence, 6),
        "grade_confidence": "" if grade_confidence is None else round(grade_confidence, 6),
        "gt_box_xyxy": "" if gt_box is None else _box(gt_box),
        "predicted_box_xyxy": "" if predicted_box is None else _box(predicted_box),
    }


@torch.no_grad()
def run(args: argparse.Namespace) -> dict:
    if args.split != "Validation":
        raise ValueError("This audit is restricted to the frozen Validation split")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset_root, manifest = args.dataset.resolve(), args.split_manifest.resolve()
    manifest_sha256 = validate_validation_manifest(dataset_root, manifest)
    detector_payload = torch.load(args.detector_checkpoint, map_location="cpu", weights_only=False)
    classifier_payload = torch.load(args.classifier_checkpoint, map_location="cpu", weights_only=False)
    for payload, name in ((detector_payload, "detector"), (classifier_payload, "classifier")):
        if payload.get("config", {}).get("test_split_used") is not False:
            raise ValueError(f"{name} checkpoint is not certified as Test-free")
    backbone = classifier_payload.get("config", {}).get("classifier_backbone", "resnet18")
    detector = create_region_detector(False, 512, 768)
    classifier = OrdinalMGIClassifier(False, backbone)
    detector.load_state_dict(detector_payload["model_state"], strict=True)
    classifier.load_state_dict(classifier_payload["model_state"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector.to(device).eval(); classifier.to(device).eval()
    threshold = float(args.region_threshold if args.region_threshold is not None else detector_payload["threshold"])
    loader = DataLoader(GingivaRegionDetectionDataset(dataset_root, "Validation"), batch_size=1,
                        shuffle=False, num_workers=args.workers, collate_fn=collate_detection,
                        pin_memory=device.type == "cuda")
    rows: list[dict] = []
    for images, targets in loader:
        image, target = images[0], targets[0]
        prediction = detector([image.to(device)])[0]
        kept = prediction["scores"].detach().cpu() >= threshold
        boxes = prediction["boxes"].detach().cpu()[kept]
        scores = prediction["scores"].detach().cpu()[kept]
        crops = crop_predictions(image, boxes)
        if len(crops):
            classifier_output = classifier(crops.to(device))
            grades = classifier.decode(classifier_output).detach().cpu()
            categorical = classifier_output["category_logits"].softmax(1).detach().cpu()
            grade_confidences = categorical.gather(1, grades.unsqueeze(1)).squeeze(1)
        else:
            grades = torch.empty(0, dtype=torch.long)
            grade_confidences = torch.empty(0)
        gt_boxes, gt_grades = target["boxes"].cpu(), target["mgi_grades"].cpu()
        matches = greedy_iou_matches(gt_boxes, boxes, args.minimum_iou)
        matched_gt = {item[0] for item in matches}
        matched_predictions = {item[1] for item in matches}
        for gt_index, prediction_index, iou in matches:
            actual, proposed = int(gt_grades[gt_index]), int(grades[prediction_index])
            rows.append(_row(target["source_id"], "matched_correct_grade" if actual == proposed else "matched_grade_error",
                             actual, proposed, iou, float(scores[prediction_index]), float(grade_confidences[prediction_index]),
                             gt_boxes[gt_index], boxes[prediction_index]))
        for gt_index in sorted(set(range(len(gt_boxes))) - matched_gt):
            rows.append(_row(target["source_id"], "unmatched_ground_truth", int(gt_grades[gt_index]), None,
                             None, None, None, gt_boxes[gt_index], None))
        for prediction_index in sorted(set(range(len(boxes))) - matched_predictions):
            rows.append(_row(target["source_id"], "unmatched_prediction", None, int(grades[prediction_index]),
                             None, float(scores[prediction_index]), float(grade_confidences[prediction_index]),
                             None, boxes[prediction_index]))
    columns = list(_row("", "", None, None, None, None, None, None, None))
    with (output / "region_error_rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    kinds = Counter(row["error_type"] for row in rows)
    matched = [row for row in rows if row["error_type"].startswith("matched_")]
    grade_errors = [int(row["grade_error"]) for row in matched]
    report = {
        "status": "completed", "evaluation_split": "Validation", "test_split_used": False,
        "source_labels_modified": False, "images_exported": False,
        "matching": {"minimum_iou": args.minimum_iou, "method": "descending_iou_one_to_one"},
        "region_threshold": threshold, "manifest_sha256": manifest_sha256,
        "detector_checkpoint": str(args.detector_checkpoint.resolve()), "detector_sha256": sha256(args.detector_checkpoint),
        "classifier_checkpoint": str(args.classifier_checkpoint.resolve()), "classifier_sha256": sha256(args.classifier_checkpoint),
        "row_counts": dict(sorted(kinds.items())), "matched_grade_mae": sum(grade_errors) / len(grade_errors) if grade_errors else None,
        "notes": ["Rows are internal model-error evidence, not clinical labels or diagnostic claims.",
                  "A matched grade error requires localization IoU at least the configured threshold."],
    }
    (output / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)); return report


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[3]
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    value.add_argument("--detector-checkpoint", type=Path, default=root / "artifacts/gingivitis-detection/two-stage-v5-pilot-20261013-02/detector_best.pt")
    value.add_argument("--classifier-checkpoint", type=Path, default=root / "artifacts/gingivitis-detection/two-stage-v5-pilot-20261013-02/classifier_best.pt")
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--split", choices=("Validation",), default="Validation")
    value.add_argument("--region-threshold", type=float)
    value.add_argument("--minimum-iou", type=float, default=0.5)
    value.add_argument("--workers", type=int, default=0)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
