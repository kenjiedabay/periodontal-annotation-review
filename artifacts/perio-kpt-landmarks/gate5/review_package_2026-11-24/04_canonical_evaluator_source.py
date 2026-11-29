"""Canonical adapter for frozen legacy Perio-KPT conventions.

This source is supplied for review only. It preserves historical engineering
definitions and is not a clinical measurement specification.
"""
from __future__ import annotations

import numpy as np

from app.perio_kpt_landmarks.geometry import calculate_rbl
from app.perio_kpt_landmarks.schema import LANDMARK_INDEX, LANDMARK_NAMES, rbl_indices


def _arrays(points):
    values = np.zeros((len(LANDMARK_NAMES), 2), dtype=float)
    available = np.zeros(len(LANDMARK_NAMES), dtype=bool)
    for name, value in points.items():
        if name in LANDMARK_INDEX and value is not None:
            values[LANDMARK_INDEX[name]] = value
            available[LANDMARK_INDEX[name]] = True
    return values, available


def _root_lengths(points, available, class_id):
    roots = {}
    for short, surface in (("m", "mesial"), ("d", "distal")):
        cej, _, apex = rbl_indices(class_id, surface)
        if available[cej] and available[apex]:
            roots[short] = float(np.linalg.norm(points[apex] - points[cej]))
    return roots


def evaluate_object_geometry(gt_points, pred_points, class_id):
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
    pred_list = [tuple(value) if pred_points.get(name) is not None else None
                 for name, value in zip(LANDMARK_NAMES, pred)]
    surfaces = {}
    for short, surface in (("m", "mesial"), ("d", "distal")):
        indices = rbl_indices(class_id, surface)
        surfaces[short] = {
            "gt": calculate_rbl(gt_list, surface, indices=indices),
            "pred": calculate_rbl(pred_list, surface, indices=indices),
        }
    return {"root_lengths": roots, "mean_root_length": mean_root,
            "nme_by_landmark": nme, "pck_hit": pck, "surfaces": surfaces}


def summarize_surfaces(rows):
    gt = [row for row in rows if row["gt_status"] == "assessable"]
    paired = [row for row in gt if row["pred_status"] == "assessable"]
    errors = np.asarray([row["pred_rbl_pct"] - row["gt_rbl_pct"] for row in paired], dtype=float)
    return {"n_gt_assessable": len(gt), "n_pred_assessable": len(paired),
            "mae_pp": float(np.abs(errors).mean()) if errors.size else None,
            "rmse_pp": float(np.sqrt(np.square(errors).mean())) if errors.size else None,
            "bias_pp": float(errors.mean()) if errors.size else None,
            "unassessable_rate": float((len(gt) - len(paired)) / len(gt)) if gt else None}


# Relevant dependency for the U3/RBL-gate review. This is the decision logic
# called by the canonical adapter; no dataset or model code is needed.
def calculate_rbl_review_excerpt(points, surface, minimum_root_pixels=5.0,
                                 maximum_projection_ratio=1.25, indices=None):
    selected = [points[index] for index in indices]
    if any(point is None for point in selected):
        return {"status": "not_assessable", "reason": "missing_landmarks"}
    cej, bone, apex = (np.asarray(point, dtype=np.float64) for point in selected)
    root = apex - cej
    root_length = float(np.linalg.norm(root))
    if not np.isfinite(root_length) or root_length < minimum_root_pixels:
        return {"status": "not_assessable", "reason": "invalid_root_length"}
    bone_vector = bone - cej
    bone_distance = float(np.linalg.norm(bone_vector))
    projection_ratio = float(np.dot(bone_vector, root) / (root_length ** 2))
    rbl_percent = 100.0 * bone_distance / root_length
    if not all(np.isfinite(value) for value in (bone_distance, projection_ratio, rbl_percent)):
        return {"status": "not_assessable", "reason": "non_finite_geometry"}
    if projection_ratio < 0 or projection_ratio > maximum_projection_ratio:
        return {"status": "not_assessable", "reason": "implausible_bone_projection"}
    return {"status": "assessable", "rbl_percent": rbl_percent}
