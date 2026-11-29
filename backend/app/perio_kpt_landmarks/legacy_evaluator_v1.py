"""Canonical adapter for the frozen legacy Perio-KPT evaluator conventions.

This module preserves historical Euclidean RBL/NME definitions for
reproducibility.  It is not a clinical measurement specification.
"""
from __future__ import annotations

import numpy as np

from .geometry import calculate_rbl
from .schema import LANDMARK_INDEX, LANDMARK_NAMES, rbl_indices


def _arrays(points: dict[str, list[float] | None]) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((len(LANDMARK_NAMES), 2), dtype=float)
    available = np.zeros(len(LANDMARK_NAMES), dtype=bool)
    for name, value in points.items():
        if name in LANDMARK_INDEX and value is not None:
            values[LANDMARK_INDEX[name]] = value
            available[LANDMARK_INDEX[name]] = True
    return values, available


def _root_lengths(points: np.ndarray, available: np.ndarray, class_id: int) -> dict[str, float]:
    roots = {}
    for short, surface in (("m", "mesial"), ("d", "distal")):
        cej, _, apex = rbl_indices(class_id, surface)
        if available[cej] and available[apex]:
            roots[short] = float(np.linalg.norm(points[apex] - points[cej]))
    return roots


def _standard_result(result: dict) -> dict:
    return {"status": result["status"], "rbl_pct": result.get("rbl_percent"), "reason": result.get("reason")}


def evaluate_object_geometry(gt_points: dict, pred_points: dict, class_id: int) -> dict:
    """Evaluate using production ``geometry.calculate_rbl`` for both surfaces."""
    gt, gt_available = _arrays(gt_points)
    pred, _ = _arrays(pred_points)
    roots = _root_lengths(gt, gt_available, class_id)
    mean_root = float(np.mean(list(roots.values()))) if roots else None
    nme, pck = {}, {}
    if mean_root:
        for name, index in LANDMARK_INDEX.items():
            if gt_available[index] and pred_points.get(name) is not None:
                value = float(np.linalg.norm(pred[index] - gt[index]) / mean_root)
                nme[name] = value
                pck[name] = {"0.10": value <= .10, "0.20": value <= .20}
    gt_list = [tuple(value) if present else None for value, present in zip(gt, gt_available)]
    pred_list = [tuple(value) if pred_points.get(name) is not None else None for name, value in zip(LANDMARK_NAMES, pred)]
    surfaces = {}
    for short, surface in (("m", "mesial"), ("d", "distal")):
        indices = rbl_indices(class_id, surface)
        surfaces[short] = {"gt": _standard_result(calculate_rbl(gt_list, surface, indices=indices)),
                           "pred": _standard_result(calculate_rbl(pred_list, surface, indices=indices))}
    return {"root_lengths": roots, "mean_root_length": mean_root, "nme_by_landmark": nme, "pck_hit": pck, "surfaces": surfaces}


def evaluate_object_cv_runner(gt_points: dict, pred_points: dict, class_id: int) -> dict:
    """Evaluate with the runner's existing RBL implementation through a thin compatibility call."""
    import train_perio_kpt_cv as cv
    result = evaluate_object_geometry(gt_points, pred_points, class_id)
    gt, gt_available = _arrays(gt_points)
    pred, pred_available = _arrays(pred_points)
    for short, surface in (("m", "mesial"), ("d", "distal")):
        result["surfaces"][short] = {
            "gt": _standard_result(cv.rbl_from_points(gt, gt_available, class_id, surface)),
            "pred": _standard_result(cv.rbl_from_points(pred, pred_available, class_id, surface)),
        }
    return result


def summarize_surfaces(rows: list[dict]) -> dict:
    """Historical GT-assessable denominator and prediction-minus-GT bias convention."""
    gt = [row for row in rows if row["gt_status"] == "assessable"]
    paired = [row for row in gt if row["pred_status"] == "assessable"]
    errors = np.asarray([row["pred_rbl_pct"] - row["gt_rbl_pct"] for row in paired], dtype=float)
    return {"n_gt_assessable": len(gt), "n_pred_assessable": len(paired),
            "mae_pp": float(np.abs(errors).mean()) if errors.size else None,
            "rmse_pp": float(np.sqrt(np.square(errors).mean())) if errors.size else None,
            "bias_pp": float(errors.mean()) if errors.size else None,
            "unassessable_rate": float((len(gt) - len(paired)) / len(gt)) if gt else None}
