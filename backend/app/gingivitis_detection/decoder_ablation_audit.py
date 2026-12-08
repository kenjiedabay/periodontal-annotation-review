"""Compare MGI decoder policies on frozen Validation detector/classifier outputs.

This audit never reads Test and never alters labels, splits, or checkpoints.
It evaluates only one-to-one IoU-matched detector boxes, so it isolates the
effect of converting the existing classifier heads into MGI0--MGI4 grades.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, mean_absolute_error, recall_score
from torch.utils.data import DataLoader

from .dataset import collate_detection
from .diagnose_photo import crop
from .train import validate_frozen_manifest
from .two_stage import (GingivaRegionDetectionDataset, MGIRegionCropDataset,
                        OrdinalMGIClassifier, create_region_detector)
from .validate_grading_policy import one_to_one_matches


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoder_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    matrix = confusion_matrix(truth, predicted, labels=range(5))
    def wilson(successes: int, total: int) -> list[float]:
        if not total:
            return [0.0, 0.0]
        z = 1.959963984540054
        p = successes / total
        denominator = 1 + z*z/total
        center = (p + z*z/(2*total)) / denominator
        radius = z * np.sqrt((p*(1-p) + z*z/(4*total)) / total) / denominator
        return [float(max(0, center-radius)), float(min(1, center+radius))]
    return {
        "macro_f1": float(f1_score(truth, predicted, labels=range(5), average="macro", zero_division=0)),
        "per_class_recall": {f"MGI{grade}": float(recall_score(
            truth, predicted, labels=[grade], average="macro", zero_division=0,
        )) for grade in range(5)},
        "per_class_recall_95_wilson_ci": {f"MGI{grade}": wilson(int(matrix[grade, grade]), int(matrix[grade].sum()))
                                            for grade in range(5)},
        "mae": float(mean_absolute_error(truth, predicted)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(truth, predicted, labels=range(5), weights="quadratic")),
        "exact_accuracy": float((truth == predicted).mean()),
        "confusion_matrix_rows_truth": matrix.tolist(),
    }


def image_bootstrap_ci(image_ids: list[str], truth: np.ndarray, predicted: np.ndarray,
                       seed: int, iterations: int) -> dict[str, list[float] | int]:
    """95% percentile intervals; resample images so correlated regions stay together."""
    groups: dict[str, list[int]] = {}
    for index, image_id in enumerate(image_ids):
        groups.setdefault(image_id, []).append(index)
    image_keys = sorted(groups)
    rng = np.random.default_rng(seed)
    macro_f1, qwk = [], []
    for _ in range(iterations):
        selected = [index for image_id in rng.choice(image_keys, size=len(image_keys), replace=True)
                    for index in groups[image_id]]
        sampled_truth, sampled_prediction = truth[selected], predicted[selected]
        macro_f1.append(float(f1_score(sampled_truth, sampled_prediction, labels=range(5), average="macro", zero_division=0)))
        qwk.append(float(cohen_kappa_score(sampled_truth, sampled_prediction, labels=range(5), weights="quadratic")))
    interval = lambda values: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
    return {"unit": "image", "images": len(image_keys), "iterations": iterations,
            "macro_f1_95_ci": interval(macro_f1), "quadratic_weighted_kappa_95_ci": interval(qwk)}


def run(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {output}")
    manifest_sha256 = validate_frozen_manifest(args.dataset, args.split_manifest)
    detector_path = args.model_dir / "detector_best.pt"
    classifier_path = args.model_dir / "classifier_best.pt"
    detector_payload = torch.load(detector_path, map_location="cpu", weights_only=False)
    classifier_payload = torch.load(classifier_path, map_location="cpu", weights_only=False)
    for name, payload in (("detector", detector_payload), ("classifier", classifier_payload)):
        if payload.get("config", {}).get("test_split_used") is not False:
            raise ValueError(f"{name} checkpoint lacks test_split_used=false provenance")
    backbone = str(classifier_payload.get("config", {}).get("classifier_backbone", "resnet18"))
    if backbone != "resnet18":
        raise ValueError(f"Expected ResNet-18 classifier, received {backbone}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = create_region_detector(False, 512, 768).to(device).eval()
    classifier = OrdinalMGIClassifier(False, backbone).to(device).eval()
    detector.load_state_dict(detector_payload["model_state"], strict=True)
    classifier.load_state_dict(classifier_payload["model_state"], strict=True)
    threshold = float(args.detector_threshold if args.detector_threshold is not None else detector_payload["threshold"])
    validation = GingivaRegionDetectionDataset(args.dataset, "Validation")
    loader = DataLoader(validation, batch_size=1, shuffle=False, collate_fn=collate_detection, num_workers=0)
    truth, image_ids, categorical_logits, ordinal_logits = [], [], [], []
    matched = ground_truth = predicted = 0
    with torch.inference_mode():
        for images, targets in loader:
            image, target = images[0].to(device), targets[0]
            result = detector([image])[0]
            boxes = result["boxes"][result["scores"] >= threshold].cpu()
            matches = one_to_one_matches(boxes, target["boxes"].cpu(), args.minimum_iou)
            ground_truth += len(target["boxes"]); predicted += len(boxes); matched += len(matches)
            for predicted_index, truth_index in matches:
                classifier_output = classifier(crop(image, boxes[predicted_index].to(device)).unsqueeze(0))
                truth.append(int(target["mgi_grades"][truth_index]))
                image_ids.append(str(target["source_id"]))
                categorical_logits.append(classifier_output["category_logits"][0].cpu().numpy())
                ordinal_logits.append(classifier_output["ordinal_logits"][0].cpu().numpy())
    if not truth:
        raise RuntimeError("No Validation boxes matched at the selected threshold/IoU")
    actual = np.asarray(truth, dtype=np.int64)
    categorical = np.stack(categorical_logits)
    ordinal = np.stack(ordinal_logits)
    category_probabilities = np.exp(categorical - categorical.max(1, keepdims=True))
    category_probabilities /= category_probabilities.sum(1, keepdims=True)
    ranks = np.arange(5, dtype=np.float32)
    categorical_expected = (category_probabilities * ranks).sum(1)
    ordinal_expected = (1.0 / (1.0 + np.exp(-ordinal))).sum(1)
    training_counts = MGIRegionCropDataset(args.dataset, "Training").class_counts().numpy().astype(np.float64)
    class_prior = training_counts / training_counts.sum()
    decoders = {
        "categorical_argmax": category_probabilities.argmax(1),
        "categorical_prior_corrected_argmax": (category_probabilities / class_prior).argmax(1),
        "ordinal_threshold_count_0_50": (1.0 / (1.0 + np.exp(-ordinal)) > 0.5).sum(1).astype(np.int64),
        "ordinal_only_round": np.rint(ordinal_expected).clip(0, 4).astype(np.int64),
        "current_fused_round": np.rint((categorical_expected + ordinal_expected) / 2).clip(0, 4).astype(np.int64),
    }
    metrics = {name: decoder_metrics(actual, values) for name, values in decoders.items()}
    confidence_intervals = {name: image_bootstrap_ci(image_ids, actual, values, args.bootstrap_seed, args.bootstrap_iterations)
                            for name, values in decoders.items()}
    report = {
        "status": "completed", "evaluation_split": "Validation", "test_split_used": False,
        "source_labels_modified": False, "images_exported": False,
        "matching": {"minimum_iou": args.minimum_iou, "method": "descending_iou_one_to_one"},
        "detector_threshold": threshold, "matched_regions": len(actual),
        "ground_truth_regions": ground_truth, "predicted_regions": predicted, "matched_localization_coverage": matched / max(1, ground_truth),
        "truth_class_counts": np.bincount(actual, minlength=5).tolist(),
        "training_class_counts_for_prior_correction": training_counts.astype(int).tolist(),
        "decoder_metrics": metrics, "image_bootstrap_confidence_intervals": confidence_intervals,
        "recommended_by_validation_macro_f1": max(metrics, key=lambda name: metrics[name]["macro_f1"]),
        "manifest_sha256": manifest_sha256,
        "detector_checkpoint": str(detector_path.resolve()), "detector_sha256": sha256(detector_path),
        "classifier_checkpoint": str(classifier_path.resolve()), "classifier_sha256": sha256(classifier_path),
        "notes": ["Decoder comparison only; no checkpoint was retrained or changed.", "The prior-corrected decoder divides softmax scores by fixed Training class prevalence; no Validation-tuned weights were searched.", "QWK supplements, not replaces, macro-F1 and per-class recall under imbalance."],
    }
    output.mkdir(parents=True)
    (output / "decoder_ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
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
    value.add_argument("--bootstrap-iterations", type=int, default=1000)
    value.add_argument("--bootstrap-seed", type=int, default=20261203)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
