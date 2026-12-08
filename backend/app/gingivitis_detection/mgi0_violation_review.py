"""Export a Validation-only visual bundle of severe MGI0 grading violations.

The bundle contains only derived review images: green is the annotated MGI0
box and red is its one-to-one IoU-matched detector box. It exists for label,
matching, and crop-context review; it does not modify source annotations.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor

from .diagnose_photo import crop
from .train import validate_frozen_manifest
from .two_stage import GingivaRegionDetectionDataset, OrdinalMGIClassifier, create_region_detector
from .validate_grading_policy import one_to_one_matches


def annotate(image: np.ndarray, truth_box: torch.Tensor, predicted_box: torch.Tensor,
             image_id: str, prediction: int) -> np.ndarray:
    canvas = image.copy()
    gt = tuple(int(round(float(value))) for value in truth_box)
    proposed = tuple(int(round(float(value))) for value in predicted_box)
    cv2.rectangle(canvas, gt[:2], gt[2:], (0, 210, 70), 3)
    cv2.rectangle(canvas, proposed[:2], proposed[2:], (30, 60, 240), 3)
    cv2.putText(canvas, f"{image_id}: annotated MGI0 (green), categorical MGI{prediction} (red)",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{image_id}: annotated MGI0 (green), categorical MGI{prediction} (red)",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def run(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing review bundle: {output}")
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
    dataset = GingivaRegionDetectionDataset(args.dataset, "Validation")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=lambda batch: tuple(zip(*batch)), num_workers=0)
    rows: list[dict[str, object]] = []
    output.mkdir(parents=True); images_dir = output / "reviews"; images_dir.mkdir()
    with torch.inference_mode():
        for images, targets in loader:
            image, target = images[0].to(device), targets[0]
            proposal = detector([image])[0]
            boxes = proposal["boxes"][proposal["scores"] >= threshold].cpu()
            matches = one_to_one_matches(boxes, target["boxes"].cpu(), args.minimum_iou)
            for predicted_index, truth_index in matches:
                actual = int(target["mgi_grades"][truth_index])
                if actual != 0:
                    continue
                classifier_output = classifier(crop(image, boxes[predicted_index].to(device)).unsqueeze(0))
                categorical_prediction = int(classifier_output["category_logits"].argmax(1)[0])
                if categorical_prediction < 2:
                    continue
                # Match detector coordinates: this is the dataset's <=1024px decoded image,
                # not the potentially much larger source file.
                bgr = cv2.cvtColor(
                    (image.detach().cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8),
                    cv2.COLOR_RGB2BGR,
                )
                truth_box, prediction_box = target["boxes"][truth_index].cpu(), boxes[predicted_index]
                annotated = annotate(bgr, truth_box, prediction_box, str(target["source_id"]), categorical_prediction)
                filename = f"{len(rows)+1:02d}_{target['source_id']}_pred-MGI{categorical_prediction}.jpg"
                if not cv2.imwrite(str(images_dir / filename), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError(f"Could not write {filename}")
                rows.append({"review_id": len(rows)+1, "image_id": target["source_id"], "true_grade": "MGI0",
                             "categorical_prediction": f"MGI{categorical_prediction}", "image": f"reviews/{filename}",
                             "ground_truth_box_xyxy": [round(float(x), 2) for x in truth_box],
                             "predicted_box_xyxy": [round(float(x), 2) for x in prediction_box]})
    with (output / "review_index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("review_id", "image_id", "true_grade", "categorical_prediction", "image", "ground_truth_box_xyxy", "predicted_box_xyxy"))
        writer.writeheader(); writer.writerows(rows)
    report = {"status": "completed", "evaluation_split": "Validation", "test_split_used": False,
              "source_labels_modified": False, "derived_review_images": len(rows),
              "selection": "annotated MGI0 matched at IoU >= 0.5 and categorical decoder predicted MGI2 or higher",
              "detector_threshold": threshold, "minimum_iou": args.minimum_iou,
              "manifest_sha256": manifest_sha256,
              "notes": ["Green box is annotated MGI0; red box is the matched detector proposal.", "Derived images are for expert review, not new clinical labels."]}
    (output / "review_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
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
