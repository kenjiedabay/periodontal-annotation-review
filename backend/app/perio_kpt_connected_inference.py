"""Research-only Mask R-CNN -> Perio-KPT connected inference preview.

This adapter does not alter either checkpoint. Root class is not predicted by
the detector, so RBL is returned as a range across the central-root and
surface-root conventions when both are geometrically valid.
"""
from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from app.perio_kpt_landmarks.evaluation import decode_heatmaps
from app.perio_kpt_landmarks.geometry import (calculate_rbl, crop_to_image,
                                              expand_box, make_letterbox_transform)
from app.perio_kpt_landmarks.model import PerioLandmarkNet
from app.perio_kpt_landmarks.rbl_regression import PerioRBLRegressor, categorized_rbl
from app.perio_kpt_landmarks.schema import LANDMARK_INDEX, LANDMARK_NAMES
from app.tooth_segmentation import service as tooth_service

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt"
RBL_CHECKPOINT = ROOT / "artifacts/perio-kpt-landmarks/gate4/rbl_regression_pilot_fold0_v1/best.pt"
RBL_CALIBRATION = ROOT / "artifacts/perio-kpt-landmarks/gate4/rbl_regression_pilot_fold0_v1/calibration.json"
# Explicit per-channel gates.  These retain the deployed 0.45 operating point;
# changing any value requires a Validation-only calibration run and a versioned
# artifact.  Keeping the mapping here prevents a future global threshold from
# silently being applied to landmarks with different score distributions.
CONFIDENCE_THRESHOLDS = {name: 0.45 for name in LANDMARK_NAMES}
UNIVERSALLY_APPLICABLE = {"CEJ-m", "BL-m", "CEJ-d", "BL-d"}


def _safe_torch_load(path: Path) -> dict[str, Any]:
    """Load legacy local checkpoints without enabling arbitrary pickle globals.

    These checkpoint containers include NumPy RNG state in addition to tensor
    state dictionaries.  The narrow allowlist keeps ``weights_only=True`` while
    accepting only the NumPy container types used by that RNG metadata.
    """
    import torch
    safe_globals = [np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                    np.dtypes.UInt32DType]
    with torch.serialization.safe_globals(safe_globals):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_state_dict"), dict):
        raise ValueError("Checkpoint must contain a plain model_state_dict mapping")
    return payload


def _batched_rbl_by_root_class(model: PerioRBLRegressor, tensor, device):
    """Evaluate the three unknown-root hypotheses in one inference batch."""
    import torch
    if any(module.training for module in model.modules()):
        raise RuntimeError("RBL root-class batching requires model.eval()")
    device_tensor = tensor.to(device)
    return model(device_tensor.repeat(3, 1, 1, 1), torch.arange(3, device=device))


class ConnectedPerioService:
    def __init__(self):
        self.lock = Lock(); self.attempted = False; self.model = None; self.load_error = None
        self.rbl_model = None; self.rbl_calibration = None; self.rbl_load_error = None

    def load(self) -> None:
        if self.attempted:
            return
        self.attempted = True
        try:
            import torch
            payload = _safe_torch_load(CHECKPOINT)
            if payload.get("completed_epoch") != 12:
                raise ValueError("Expected immutable epoch-12 best checkpoint")
            model = PerioLandmarkNet(11)
            model.load_state_dict(payload["model_state_dict"], strict=True)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = model.to(self.device).eval()
            try:
                import json
                rbl_payload = _safe_torch_load(RBL_CHECKPOINT)
                rbl_model = PerioRBLRegressor()
                rbl_model.load_state_dict(rbl_payload["model_state_dict"], strict=True)
                self.rbl_model = rbl_model.to(self.device).eval()
                self.rbl_calibration = json.loads(RBL_CALIBRATION.read_text(encoding="utf-8"))
            except Exception as error:
                logging.exception("Experimental RBL checkpoint unavailable")
                self.rbl_load_error = f"{type(error).__name__}: {error}"
        except Exception as error:
            logging.exception("Perio-KPT checkpoint unavailable")
            self.load_error = f"{type(error).__name__}: {error}"

    @staticmethod
    def _measurement(points: list[tuple[float, float]], confidence: list[float], surface: str) -> dict[str, Any]:
        if surface == "mesial":
            cej, bone, surface_root = (LANDMARK_INDEX[x] for x in ("CEJ-m", "BL-m", "RL-m"))
        else:
            cej, bone, surface_root = (LANDMARK_INDEX[x] for x in ("CEJ-d", "BL-d", "RL-d"))
        central_root = LANDMARK_INDEX["RL-c"]
        required = {cej, bone}
        if any(confidence[index] < CONFIDENCE_THRESHOLDS[LANDMARK_NAMES[index]] for index in required):
            return {"status": "not_assessable", "reason": "low_landmark_confidence",
                    "confidence_thresholds": {LANDMARK_NAMES[index]: CONFIDENCE_THRESHOLDS[LANDMARK_NAMES[index]]
                                              for index in required}}
        surface_value = (calculate_rbl(points, surface, indices=(cej, bone, surface_root))
                         if confidence[surface_root] >= CONFIDENCE_THRESHOLDS[LANDMARK_NAMES[surface_root]]
                         else {"status": "not_assessable", "reason": "low_root_landmark_confidence"})
        central_value = (calculate_rbl(points, surface, indices=(cej, bone, central_root))
                         if confidence[central_root] >= CONFIDENCE_THRESHOLDS[LANDMARK_NAMES[central_root]]
                         else {"status": "not_assessable", "reason": "low_root_landmark_confidence"})
        valid = [x["rbl_percent"] for x in (surface_value, central_value) if x["status"] == "assessable"]
        if not valid:
            root_reasons = {value.get("reason") for value in (surface_value, central_value)}
            reason = ("low_root_landmark_confidence"
                      if root_reasons == {"low_root_landmark_confidence"} else "invalid_geometry")
            return {"status": "not_assessable", "reason": reason,
                    "geometry": {"surface_root": surface_value, "central_root": central_value}}
        return {"status": "uncertain", "reason": "root_class_not_predicted",
                "preliminary_rbl_range_percent": [min(valid), max(valid)],
                "surface_root_percent": surface_value.get("rbl_percent"),
                "central_root_percent": central_value.get("rbl_percent"),
                "confidence_thresholds": {name: CONFIDENCE_THRESHOLDS[name]
                                          for name in (LANDMARK_NAMES[cej], LANDMARK_NAMES[bone],
                                                       LANDMARK_NAMES[surface_root], LANDMARK_NAMES[central_root])}}

    @staticmethod
    def _landmark_records(image_points: list[tuple[float, float]], confidence: list[float],
                          measurements: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Expose only confidence- and geometry-gated landmark coordinates.

        Root class is not predicted by the connected detector.  Root-specific
        and auxiliary channels therefore remain withheld even when their raw
        heatmap maximum is high.  A failed surface geometry gate also withholds
        its CEJ/bone pair instead of sending invalid coordinates to the UI.

        Deliberate coverage tradeoff: CEJ and bone coordinates are also
        withheld when no root hypothesis passes confidence, because anatomical
        ordering is validated along a CEJ-to-root axis.  Showing the pair
        without a trustworthy axis would bypass the geometry gate.  This lowers
        display coverage by design and is not evidence that the CEJ/bone
        heatmap maxima themselves were below threshold.
        """
        surface_withholding: dict[str, str] = {}
        for surface, names in (("mesial", ("CEJ-m", "BL-m")),
                               ("distal", ("CEJ-d", "BL-d"))):
            if measurements[surface]["status"] == "not_assessable":
                measurement_reason = measurements[surface].get("reason")
                reason = ("surface_pair_incomplete"
                          if measurement_reason in {"low_landmark_confidence", "low_root_landmark_confidence"}
                          else "invalid_or_incomplete_surface_geometry")
                surface_withholding.update({name: reason for name in names})

        records: list[dict[str, Any]] = []
        for index, (name, point) in enumerate(zip(LANDMARK_NAMES, image_points)):
            threshold = CONFIDENCE_THRESHOLDS[name]
            reason = None
            if name in surface_withholding:
                reason = surface_withholding[name]
            elif confidence[index] < threshold:
                reason = "below_landmark_confidence_threshold"
            elif name not in UNIVERSALLY_APPLICABLE:
                reason = "root_class_or_landmark_applicability_unverified"
            if reason is not None:
                records.append({"type": name, "confidence": confidence[index],
                                "confidence_threshold": threshold,
                                "confidence_status": "uncertain", "withheld_reason": reason})
            else:
                records.append({"type": name, "x": point[0], "y": point[1],
                                "confidence": confidence[index], "confidence_threshold": threshold,
                                "confidence_status": "acceptable", "withheld_reason": None})
        return records

    @staticmethod
    def _overall_rbl(instances: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate available tooth-surface estimates for this radiograph.

        The arithmetic mean describes only the tooth surfaces visible in the
        uploaded image.  The highest surface is retained separately because it
        is useful for localization but must not be presented as the overall
        value.
        """
        surfaces: list[dict[str, Any]] = []
        for instance in instances:
            for surface in ("mesial", "distal"):
                value = instance.get("direct_rbl", {}).get(surface, {})
                estimate = value.get("rbl_percent")
                if estimate is None or not np.isfinite(estimate):
                    continue
                interval = value.get("uncertainty_interval_percent")
                low, high = (interval if isinstance(interval, list) and len(interval) == 2
                             else (estimate, estimate))
                surfaces.append({"instance_id": instance.get("instance_id"), "surface": surface,
                                 "rbl_percent": float(estimate), "low": float(low),
                                 "high": float(high), "status": value.get("status", "uncertain")})
        possible_surface_count = len(instances) * 2
        if not surfaces:
            return {"status": "not_assessable", "overall_rbl_percent": None,
                    "category": None, "best_guess_category": None,
                    "included_surface_count": 0,
                    "possible_surface_count": possible_surface_count,
                    "reason": "no_available_surface_estimates",
                    "clinical_periodontitis_stage": None}

        estimate = float(np.mean([item["rbl_percent"] for item in surfaces]))
        # Averaging the calibrated per-surface bounds gives a transparent
        # uncertainty interval for the same arithmetic-mean estimand.
        low = float(np.mean([item["low"] for item in surfaces]))
        high = float(np.mean([item["high"] for item in surfaces]))
        best_guess = categorized_rbl(estimate, 0.0)["best_guess_category"]
        stable_category = (best_guess if categorized_rbl(low, 0.0)["best_guess_category"] ==
                           categorized_rbl(high, 0.0)["best_guess_category"] == best_guess else None)
        highest = max(surfaces, key=lambda item: item["rbl_percent"])
        reliable = stable_category is not None and all(item["status"] == "acceptable" for item in surfaces)
        return {"status": "acceptable" if reliable else "uncertain",
                "overall_rbl_percent": estimate,
                "category": stable_category,
                "best_guess_category": best_guess,
                "uncertainty_interval_percent": [low, high],
                "included_surface_count": len(surfaces),
                "possible_surface_count": possible_surface_count,
                "highest_surface": {"instance_id": highest["instance_id"],
                                    "surface": highest["surface"],
                                    "rbl_percent": highest["rbl_percent"]},
                "aggregation": "arithmetic_mean_of_available_mesial_and_distal_surface_estimates",
                "scope": "detected_tooth_surfaces_in_uploaded_radiograph_only",
                "wording": "overall radiographic bone loss may be present",
                "recommendation": "clinical periodontal examination required",
                "clinical_periodontitis_stage": None}

    def predict(self, image_id: str, original: np.ndarray, *, detector=None) -> dict[str, Any]:
        detection = (detector or tooth_service).predict(image_id, original)
        response: dict[str, Any] = {"image_id": image_id, "task": "connected_perio_kpt_research_preview",
            "model_status": "unavailable", "detector_status": detection["model_status"],
            "detector_version": detection["model_version"], "landmark_model_version": "perio_kpt_fold0_epoch12",
            "landmark_postprocess_version": "confidence_geometry_applicability_gate_v1",
            "landmark_confidence_thresholds": CONFIDENCE_THRESHOLDS,
            "rbl_model_status": "available" if self.rbl_model is not None else "unavailable",
            "rbl_model_version": "perio_kpt_direct_rbl_fold0_epoch5_experimental",
            "width": detection["width"], "height": detection["height"], "instances": [],
            "tooth_protection_mask_urls": [item["mask_url"] for item in detection["instances"] if item.get("mask_url")],
            "overall_rbl": {"status": "not_assessable", "overall_rbl_percent": None,
                            "category": None, "best_guess_category": None,
                            "included_surface_count": 0, "possible_surface_count": 0,
                            "reason": "inference_not_completed", "clinical_periodontitis_stage": None},
            "disclaimer": "Experimental research preview. Bone loss may be present. This is not a definitive diagnosis. Clinical periodontal examination is required.",
            "limitations": ["Connected predicted-crop evaluation has not been completed.",
                            "The tooth detector does not predict root class or FDI tooth number.",
                            "Root-specific and auxiliary landmark coordinates are withheld until root class and applicability are verified.",
                            "Per-landmark confidence thresholds currently retain the common 0.45 operating point pending Validation-only calibration.",
                            "RBL categories have very low validated acceptable coverage and are normally returned as uncertain.",
                            "Radiographic categories are not clinical periodontitis Stage I-IV."]}
        if detection["model_status"] != "available":
            response["model_error"] = detection.get("model_error", "Tooth detector unavailable")
            return response
        with self.lock:
            self.load()
            response["rbl_model_status"] = "available" if self.rbl_model is not None else "unavailable"
            if self.rbl_load_error:
                response["rbl_model_error"] = self.rbl_load_error
            if self.model is None:
                response["model_error"] = self.load_error or "Perio-KPT model unavailable"
                return response
            import torch
            gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
            height, width = gray.shape
            for detected in detection["instances"]:
                try:
                    expanded = expand_box(detected["bbox"], width, height, 0.20)
                    transform = make_letterbox_transform(expanded, width, height, 256)
                    x1, y1, _, _ = transform.crop_xyxy
                    affine = np.asarray([[transform.scale, 0, transform.offset_x-transform.scale*x1],
                                         [0, transform.scale, transform.offset_y-transform.scale*y1]], dtype=np.float32)
                    crop = cv2.warpAffine(gray, affine, (256, 256), flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    valid = np.zeros((256, 256), dtype=np.float32)
                    valid[transform.offset_y:transform.offset_y+transform.resized_height,
                          transform.offset_x:transform.offset_x+transform.resized_width] = 1
                    tensor = torch.from_numpy(crop.astype(np.float32)/255).unsqueeze(0).repeat(3,1,1).unsqueeze(0)
                    content = torch.from_numpy(valid).unsqueeze(0)
                    with torch.inference_mode():
                        device_tensor = tensor.to(self.device)
                        probabilities = self.model(device_tensor).sigmoid().cpu()
                        rbl_by_class = (_batched_rbl_by_root_class(
                            self.rbl_model, tensor, self.device,
                        ).cpu().numpy() if self.rbl_model is not None else None)
                    crop_points, confidence = decode_heatmaps(probabilities, content)
                    image_points = [crop_to_image(point.tolist(), transform) for point in crop_points[0]]
                    conf = confidence[0].tolist()
                    measurements = {surface: self._measurement(image_points, conf, surface)
                                    for surface in ("mesial", "distal")}
                    landmarks = self._landmark_records(image_points, conf, measurements)
                    direct_rbl = {}
                    for surface_index, surface in enumerate(("mesial", "distal")):
                        if rbl_by_class is None or self.rbl_calibration is None:
                            direct_rbl[surface] = {"status": "unavailable", "reason": self.rbl_load_error or "RBL model unavailable"}
                            continue
                        values = rbl_by_class[:, surface_index]
                        estimate = float(values.mean()); spread = float(values.max()-values.min())
                        radius = float(self.rbl_calibration["error_radius_percentage_points"][surface]) + spread/2
                        direct_rbl[surface] = {**categorized_rbl(estimate, radius),
                            "root_class_range_percent": [float(values.min()), float(values.max())],
                            "root_class_status": "unknown", "experimental": True}
                    available_rbl = [(surface, value) for surface, value in direct_rbl.items()
                                     if value.get("rbl_percent") is not None]
                    if available_rbl:
                        highest_surface, highest_value = max(available_rbl, key=lambda item: item[1]["rbl_percent"])
                        periodontal_guess = {
                            "status": "experimental_guess",
                            "category": highest_value["best_guess_category"],
                            "highest_estimated_surface": highest_surface,
                            "highest_rbl_percent": highest_value["rbl_percent"],
                            "reliability": "acceptable" if all(value.get("status") == "acceptable" for _, value in available_rbl) else "uncertain",
                            "wording": "radiographic periodontal bone-loss pattern may be present",
                            "recommendation": "clinical periodontal examination required",
                            "clinical_periodontitis_stage": None,
                        }
                    else:
                        periodontal_guess = {"status": "not_assessable", "category": None,
                                             "reason": "RBL model unavailable",
                                             "clinical_periodontitis_stage": None}
                    response["instances"].append({"instance_id": detected["instance_id"],
                        "detector_confidence": detected["confidence"], "bbox": detected["bbox"],
                        "expanded_bbox": list(expanded), "root_class": "unknown", "landmarks": landmarks,
                        "measurements": measurements, "direct_rbl": direct_rbl,
                        "radiographic_periodontal_guess": periodontal_guess})
                except Exception as error:
                    response["instances"].append({"instance_id": detected["instance_id"], "bbox": detected["bbox"],
                        "expanded_bbox": None, "root_class": "unknown", "landmarks": [], "measurements": {},
                        "error": f"{type(error).__name__}: {error}"})
            response["overall_rbl"] = self._overall_rbl(response["instances"])
            response["model_status"] = "available"
        return response


service = ConnectedPerioService()
