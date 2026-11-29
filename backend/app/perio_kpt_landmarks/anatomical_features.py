"""Small, interpretable anatomical features for Perio-KPT auxiliary losses.

The features are derived only from landmarks already supplied by an annotation
or a model prediction. Missing landmarks stay masked; they are never imputed.
This module does not alter the existing v1/v2 model interfaces.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .schema import LANDMARK_INDEX, TOOTH_CLASSES, rbl_indices


def _point(points: Iterable[tuple[float, float] | None], index: int) -> np.ndarray | None:
    values = list(points)
    value = values[index]
    if value is None or not np.all(np.isfinite(value)):
        return None
    return np.asarray(value, dtype=np.float32)


def _distance(first: np.ndarray | None, second: np.ndarray | None, scale: float) -> float:
    if first is None or second is None or scale <= 0:
        return 0.0
    return float(np.linalg.norm(first - second) / scale)


def anatomical_feature_vector(points: Iterable[tuple[float, float] | None], class_id: int,
                              *, output_size: float = 256.0) -> np.ndarray:
    """Return a fixed finite vector for auxiliary geometry supervision.

    Layout: 3 root-class indicators, 11 availability indicators, 22 normalized
    landmark coordinates, 6 normalized surface distances/projections, and one
    mesial-distal separation. Coordinates for missing landmarks are zero and
    their availability indicators identify the mask.
    """
    if class_id not in TOOTH_CLASSES:
        raise ValueError("anatomical features require a single-, double-, or triple-root class")
    values = list(points)
    if len(values) != 11:
        raise ValueError("expected 11 Perio-KPT landmarks")
    availability = np.asarray([1.0 if value is not None and np.all(np.isfinite(value)) else 0.0
                               for value in values], dtype=np.float32)
    coords = np.zeros((11, 2), dtype=np.float32)
    for index, value in enumerate(values):
        if availability[index]:
            coords[index] = np.asarray(value, dtype=np.float32) / float(output_size)

    root_length = 0.0
    for surface in ("mesial", "distal"):
        cej, _, apex = rbl_indices(class_id, surface)
        cej_point, apex_point = _point(values, cej), _point(values, apex)
        root_length = max(root_length, _distance(cej_point, apex_point, 1.0))
    root_length = max(root_length, 1e-6)
    geometry: list[float] = []
    for surface in ("mesial", "distal"):
        cej, bone, apex = rbl_indices(class_id, surface)
        cej_point, bone_point, apex_point = (_point(values, index) for index in (cej, bone, apex))
        geometry.extend([
            _distance(cej_point, bone_point, root_length),
            _distance(cej_point, apex_point, root_length),
            (float(np.dot(bone_point - cej_point, apex_point - cej_point)
                   / max(np.dot(apex_point - cej_point, apex_point - cej_point), 1e-6))
             if cej_point is not None and bone_point is not None and apex_point is not None else 0.0),
        ])
    cej_m, cej_d = _point(values, LANDMARK_INDEX["CEJ-m"]), _point(values, LANDMARK_INDEX["CEJ-d"])
    separation = _distance(cej_m, cej_d, root_length)
    class_one_hot = np.zeros(3, dtype=np.float32)
    class_one_hot[class_id] = 1.0
    return np.concatenate([class_one_hot, availability, coords.reshape(-1),
                           np.asarray(geometry, dtype=np.float32), np.asarray([separation], dtype=np.float32)])
