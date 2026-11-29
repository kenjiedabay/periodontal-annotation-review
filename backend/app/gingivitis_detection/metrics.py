from __future__ import annotations
#metrics.py/gingivitis_detection
from collections import defaultdict

import numpy as np
import torch


def box_iou(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.numel() == 0 or right.numel() == 0:
        return torch.zeros((len(left), len(right)))
    top_left = torch.maximum(left[:, None, :2], right[None, :, :2])
    bottom_right = torch.minimum(left[:, None, 2:], right[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(2)
    left_area = (left[:, 2] - left[:, 0]) * (left[:, 3] - left[:, 1])
    right_area = (right[:, 2] - right[:, 0]) * (right[:, 3] - right[:, 1])
    return intersection / (left_area[:, None] + right_area[None, :] - intersection).clamp(min=1e-8)


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    recall_points = np.linspace(0, 1, 101)
    values = [precision[recall >= point].max() if np.any(recall >= point) else 0.0 for point in recall_points]
    return float(np.mean(values))


def detection_metrics(samples: list[dict], class_ids=range(1, 6), score_threshold: float = 0.5) -> dict:
    thresholds = [round(0.5 + 0.05 * index, 2) for index in range(10)]
    ap_by_threshold: dict[str, dict[str, float]] = {}
    per_class: dict[str, dict] = {str(class_id): {} for class_id in class_ids}
    for threshold in thresholds:
        threshold_ap = {}
        for class_id in class_ids:
            gt_count = sum(int((sample["gt_labels"] == class_id).sum()) for sample in samples)
            candidates = []
            gt_by_image = {}
            for image_index, sample in enumerate(samples):
                gt = sample["gt_boxes"][sample["gt_labels"] == class_id]
                gt_by_image[image_index] = {"boxes": gt, "matched": torch.zeros(len(gt), dtype=torch.bool)}
                mask = sample["pred_labels"] == class_id
                for box, score in zip(sample["pred_boxes"][mask], sample["pred_scores"][mask]):
                    candidates.append((float(score), image_index, box))
            candidates.sort(key=lambda item: item[0], reverse=True)
            tp, fp = [], []
            for _, image_index, box in candidates:
                state = gt_by_image[image_index]
                ious = box_iou(box.unsqueeze(0), state["boxes"]).squeeze(0)
                if len(ious):
                    best = int(torch.argmax(ious))
                    matched = float(ious[best]) >= threshold and not bool(state["matched"][best])
                else:
                    matched = False
                tp.append(1 if matched else 0); fp.append(0 if matched else 1)
                if matched: state["matched"][best] = True
            if gt_count and candidates:
                tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
                recall = tp_cum / gt_count; precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
                ap = _average_precision(recall, precision)
            else:
                ap = 0.0
            threshold_ap[str(class_id)] = ap
        ap_by_threshold[f"{threshold:.2f}"] = threshold_ap

    confusion = np.zeros((6, 6), dtype=np.int64)
    stats = {class_id: defaultdict(int) for class_id in class_ids}
    matched_grade_errors: list[int] = []
    matched_localizations = 0
    total_ground_truth = 0
    for sample in samples:
        keep = sample["pred_scores"] >= score_threshold
        pred_boxes, pred_labels = sample["pred_boxes"][keep], sample["pred_labels"][keep]
        gt_boxes, gt_labels = sample["gt_boxes"], sample["gt_labels"]
        total_ground_truth += len(gt_boxes)
        pairs = []
        ious = box_iou(gt_boxes, pred_boxes)
        for gt_index in range(len(gt_boxes)):
            for pred_index in range(len(pred_boxes)):
                if float(ious[gt_index, pred_index]) >= 0.5:
                    pairs.append((float(ious[gt_index, pred_index]), gt_index, pred_index))
        used_gt, used_pred = set(), set()
        for _, gt_index, pred_index in sorted(pairs, reverse=True):
            if gt_index in used_gt or pred_index in used_pred: continue
            used_gt.add(gt_index); used_pred.add(pred_index)
            gt_class, pred_class = int(gt_labels[gt_index]), int(pred_labels[pred_index])
            matched_localizations += 1
            matched_grade_errors.append(abs((gt_class - 1) - (pred_class - 1)))
            confusion[gt_class, pred_class] += 1
            if gt_class == pred_class: stats[gt_class]["tp"] += 1
            else:
                stats[gt_class]["fn"] += 1; stats[pred_class]["fp"] += 1
        for gt_index in set(range(len(gt_boxes))) - used_gt:
            gt_class = int(gt_labels[gt_index]); confusion[gt_class, 0] += 1; stats[gt_class]["fn"] += 1
        for pred_index in set(range(len(pred_boxes))) - used_pred:
            pred_class = int(pred_labels[pred_index]); confusion[0, pred_class] += 1; stats[pred_class]["fp"] += 1

    f1_values = []
    for class_id in class_ids:
        tp, fp, fn = stats[class_id]["tp"], stats[class_id]["fp"], stats[class_id]["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        aps = [ap_by_threshold[key][str(class_id)] for key in ap_by_threshold]
        per_class[str(class_id)] = {"precision": precision, "recall": recall, "f1": f1,
                                    "ap50": aps[0], "map50_95": float(np.mean(aps)),
                                    "tp": tp, "fp": fp, "fn": fn}
        f1_values.append(f1)
    return {
        "map50": float(np.mean([ap_by_threshold["0.50"][str(c)] for c in class_ids])),
        "map50_95": float(np.mean([value for threshold in ap_by_threshold.values() for value in threshold.values()])),
        "macro_f1": float(np.mean(f1_values)),
        "score_threshold_for_f1": score_threshold,
        "matched_grade_mae": float(np.mean(matched_grade_errors)) if matched_grade_errors else None,
        "matched_grade_count": matched_localizations,
        "matched_localization_coverage": matched_localizations / total_ground_truth if total_ground_truth else 0.0,
        "per_class": per_class,
        "confusion_matrix_rows_gt_cols_prediction_0_is_unmatched": confusion.tolist(),
        "ap_by_iou": ap_by_threshold,
    }
