r"""Frozen-VALIDATION evidence for the two-stage grade-acceptance policy.

This module always constructs ``GingivaRegionDetectionDataset(..., "Validation")``;
it has no Test-split argument. Run from ``backend``:

  .venv\Scripts\python.exe -m app.gingivitis_detection.validate_grading_policy ^
      --dataset ..\datasets\prepared\project_dataset\gingivitis_clean_v1\cleaned\Dataset ^
      --model-dir ..\artifacts\gingivitis-detection\two-stage-v5-pilot-20261013-02
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from .dataset import collate_detection
from .diagnose_photo import crop
from .policy_report import report
from .two_stage import GingivaRegionDetectionDataset, OrdinalMGIClassifier, create_region_detector


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    shifted = scaled - scaled.max(1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(1, keepdims=True)


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    total = 0.0
    for low, high in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            total += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    return total


def one_to_one_matches(predicted: torch.Tensor, truth: torch.Tensor, minimum_iou: float) -> list[tuple[int, int]]:
    """Greedily match descending IoU pairs so neither side is counted twice."""
    if not len(predicted) or not len(truth):
        return []
    overlaps = box_iou(predicted, truth)
    candidates = [(float(overlaps[predicted_index, truth_index]), predicted_index, truth_index)
                  for predicted_index in range(len(predicted)) for truth_index in range(len(truth))
                  if overlaps[predicted_index, truth_index] >= minimum_iou]
    matched_predictions: set[int] = set()
    matched_truth: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, predicted_index, truth_index in sorted(candidates, reverse=True):
        if predicted_index not in matched_predictions and truth_index not in matched_truth:
            matched_predictions.add(predicted_index)
            matched_truth.add(truth_index)
            matches.append((predicted_index, truth_index))
    return matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--det-threshold", type=float)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--cut", type=int, default=2, choices=(1, 2, 3, 4), help="ordinal P(grade >= cut) report")
    args = parser.parse_args()
    if not 0 <= args.iou <= 1:
        raise ValueError("--iou must be between 0 and 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector_payload = torch.load(args.model_dir / "detector_best.pt", map_location="cpu", weights_only=False)
    classifier_payload = torch.load(args.model_dir / "classifier_best.pt", map_location="cpu", weights_only=False)
    if detector_payload.get("config", {}).get("test_split_used") is not False or classifier_payload.get("config", {}).get("test_split_used") is not False:
        raise ValueError("Refusing checkpoint without test_split_used=false provenance")
    classifier_backbone = str(classifier_payload.get("config", {}).get("classifier_backbone", "resnet18"))
    if classifier_backbone != "resnet18":
        raise ValueError(f"Expected the promoted ResNet-18 classifier, found {classifier_backbone}")

    detector = create_region_detector(False, 512, 768)
    detector.load_state_dict(detector_payload["model_state"], strict=True)
    detector.to(device).eval()
    classifier = OrdinalMGIClassifier(False, classifier_backbone)
    classifier.load_state_dict(classifier_payload["model_state"], strict=True)
    classifier.to(device).eval()
    threshold = args.det_threshold if args.det_threshold is not None else float(detector_payload.get("threshold", 0.70))

    validation = GingivaRegionDetectionDataset(args.dataset, "Validation")
    loader = DataLoader(validation, batch_size=1, shuffle=False, collate_fn=collate_detection, num_workers=0)
    truth_grades: list[int] = []
    fused_grades: list[int] = []
    categorical_logits: list[np.ndarray] = []
    cumulative_probabilities: list[np.ndarray] = []
    ground_truth_total = matched_ground_truth = false_positives = images = 0

    with torch.no_grad():
        for batch_images, targets in loader:
            image, target = batch_images[0].to(device), targets[0]
            images += 1
            output = detector([image])[0]
            keep = output["scores"] >= threshold
            boxes = output["boxes"][keep].cpu()
            ground_truth = target["boxes"].cpu()
            grades = target["mgi_grades"].cpu()
            ground_truth_total += len(ground_truth)
            matches = one_to_one_matches(boxes, ground_truth, args.iou)
            matched_ground_truth += len(matches)
            false_positives += len(boxes) - len(matches)
            for predicted_index, truth_index in matches:
                values = classifier(crop(image, boxes[predicted_index].to(device)).unsqueeze(0))
                truth_grades.append(int(grades[truth_index]))
                fused_grades.append(int(classifier.decode(values)[0]))
                categorical_logits.append(values["category_logits"][0].cpu().numpy())
                cumulative_probabilities.append(values["ordinal_logits"].sigmoid()[0].cpu().numpy())

    if not truth_grades:
        print("No one-to-one matched Validation boxes; nothing to analyse.")
        return
    true = np.asarray(truth_grades)
    fused = np.asarray(fused_grades)
    logits = np.stack(categorical_logits)
    cumulative = np.stack(cumulative_probabilities)
    probabilities = softmax(logits)
    fused_confidence = probabilities[np.arange(len(fused)), fused]
    exact = fused == true
    within_one = np.abs(fused - true) <= 1

    print(f"\nVALIDATION ONLY: {images} images, detector threshold {threshold:.2f}, IoU >= {args.iou}")
    print("Checkpoint provenance: detector and classifier both record test_split_used=false")
    print(f"Detector: found {matched_ground_truth}/{ground_truth_total} ground-truth regions (recall {matched_ground_truth / max(1, ground_truth_total):.3f}); {false_positives} one-to-one unmatched boxes")
    print(f"Grader on {len(true)} matched boxes: exact {exact.mean():.3f}, within one grade {within_one.mean():.3f}")
    print("  true grade counts MGI0..4:", np.bincount(true, minlength=5).tolist())
    print(f"  mean fused-grade probability {fused_confidence.mean():.3f}, fused-grade ECE {expected_calibration_error(fused_confidence, exact):.3f}")

    print("\nGrade-acceptance threshold (categorical probability of fused grade): coverage vs accuracy among accepted")
    print("  threshold  coverage  exact   within-one")
    for grade_threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        accepted = fused_confidence >= grade_threshold
        values = f"{exact[accepted].mean():.3f}   {within_one[accepted].mean():.3f}" if accepted.any() else "-       -"
        print(f"  {grade_threshold:.2f}       {accepted.mean():.3f}     {values}")

    positive = true >= args.cut
    ordinal_score = cumulative[:, args.cut - 1]
    print(f"\nOrdinal head: P(grade >= MGI{args.cut}) (positives: {int(positive.sum())} of {len(positive)})")
    print("  threshold  flagged  recall  precision")
    for ordinal_threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        flagged = ordinal_score >= ordinal_threshold
        true_positive = int((flagged & positive).sum())
        print(f"  {ordinal_threshold:.2f}       {flagged.mean():.3f}    {true_positive / max(1, int(positive.sum())):.3f}   {true_positive / max(1, int(flagged.sum())):.3f}")

    best_temperature, best_nll = 1.0, float("inf")
    for temperature in np.arange(0.5, 3.01, 0.25):
        nll = float(-np.log(softmax(logits, float(temperature))[np.arange(len(true)), true] + 1e-9).mean())
        if nll < best_nll:
            best_temperature, best_nll = float(temperature), nll
    calibrated_probabilities = softmax(logits, best_temperature)
    calibrated_fused_confidence = calibrated_probabilities[np.arange(len(fused)), fused]
    print(f"\nTemperature scaling: best T = {best_temperature:.2f} (T>1 indicates over-confidence under this NLL fit). Fused-grade ECE {expected_calibration_error(fused_confidence, exact):.3f} -> {expected_calibration_error(calibrated_fused_confidence, exact):.3f}")
    report(true, fused, logits, cumulative)
    print("\nProtocol: select a policy from this Validation-only output, freeze it, then use Test once for final evaluation.")


if __name__ == "__main__":
    main()
