"""Compare detector-crop and annotation-crop grading for severe Validation MGI0 errors."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import collate_detection
from .diagnose_photo import crop
from .train import validate_frozen_manifest
from .two_stage import GingivaRegionDetectionDataset, OrdinalMGIClassifier, create_region_detector
from .validate_grading_policy import one_to_one_matches


def run(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {output}")
    manifest_sha256 = validate_frozen_manifest(args.dataset, args.split_manifest)
    detector_payload = torch.load(args.model_dir / "detector_best.pt", map_location="cpu", weights_only=False)
    classifier_payload = torch.load(args.model_dir / "classifier_best.pt", map_location="cpu", weights_only=False)
    if detector_payload.get("config", {}).get("test_split_used") is not False or classifier_payload.get("config", {}).get("test_split_used") is not False:
        raise ValueError("Refusing checkpoint without Validation-only provenance")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = create_region_detector(False, 512, 768).to(device).eval()
    classifier = OrdinalMGIClassifier(False, "resnet18").to(device).eval()
    detector.load_state_dict(detector_payload["model_state"], strict=True)
    classifier.load_state_dict(classifier_payload["model_state"], strict=True)
    threshold = float(args.detector_threshold if args.detector_threshold is not None else detector_payload["threshold"])
    loader = DataLoader(GingivaRegionDetectionDataset(args.dataset, "Validation"), batch_size=1,
                        shuffle=False, collate_fn=collate_detection, num_workers=0)
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for images, targets in loader:
            image, target = images[0].to(device), targets[0]
            result = detector([image])[0]
            boxes = result["boxes"][result["scores"] >= threshold].cpu()
            for predicted_index, truth_index in one_to_one_matches(boxes, target["boxes"].cpu(), args.minimum_iou):
                if int(target["mgi_grades"][truth_index]) != 0:
                    continue
                detector_values = classifier(crop(image, boxes[predicted_index].to(device)).unsqueeze(0))
                detector_grade = int(detector_values["category_logits"].argmax(1)[0])
                if detector_grade < 2:
                    continue
                annotation_values = classifier(crop(image, target["boxes"][truth_index].to(device)).unsqueeze(0))
                annotation_grade = int(annotation_values["category_logits"].argmax(1)[0])
                rows.append({"image_id": target["source_id"], "true_grade": "MGI0",
                             "detector_crop_categorical_grade": f"MGI{detector_grade}",
                             "annotation_crop_categorical_grade": f"MGI{annotation_grade}",
                             "grade_change_annotation_minus_detector": annotation_grade-detector_grade})
    detector_distribution = Counter(row["detector_crop_categorical_grade"] for row in rows)
    annotation_distribution = Counter(row["annotation_crop_categorical_grade"] for row in rows)
    report = {"status": "completed", "evaluation_split": "Validation", "test_split_used": False,
              "source_labels_modified": False, "matched_mgi0_detector_mgi2plus_cases": len(rows),
              "detector_threshold": threshold, "minimum_iou": args.minimum_iou,
              "detector_crop_distribution": dict(sorted(detector_distribution.items())),
              "annotation_crop_distribution": dict(sorted(annotation_distribution.items())),
              "annotation_crop_mgi0_or_mgi1_count": sum(row["annotation_crop_categorical_grade"] in {"MGI0", "MGI1"} for row in rows),
              "annotation_crop_lower_than_detector_count": sum(int(row["grade_change_annotation_minus_detector"]) < 0 for row in rows),
              "manifest_sha256": manifest_sha256,
              "interpretation_boundary": "A grade drop on annotation crops supports crop-context sensitivity but does not establish an annotation error or clinical label."}
    output.mkdir(parents=True)
    with (output / "case_rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else ("image_id",))
        writer.writeheader(); writer.writerows(rows)
    (output / "crop_context_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[3]
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", type=Path, default=root / "datasets/prepared/project_dataset/gingivitis_clean_v1/cleaned/Dataset")
    value.add_argument("--split-manifest", type=Path, default=root / "artifacts/gingivitis-image-level-split-v2/split_manifest.csv")
    value.add_argument("--model-dir", type=Path, default=root / "backend/artifacts/gingivitis-detection/candidate-region-recall-retrain-rerun")
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--detector-threshold", type=float)
    value.add_argument("--minimum-iou", type=float, default=0.5)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
