"""Lazy inference for the promoted two-stage gingivitis model.

The default service separates class-agnostic gingival-region detection from
crop-level MGI grading. The frozen legacy categorical detector remains an
automatic fallback if the promoted checkpoints cannot load.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from .dataset import CLASS_NAMES
from .model import create_model
from .two_stage import MGI_NAMES, OrdinalMGIClassifier, create_region_detector


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TWO_STAGE_DIR = Path(os.getenv(
    "GINGIVITIS_TWO_STAGE_DIR",
    PROJECT_ROOT / "backend" / "artifacts" / "gingivitis-detection" /
    "candidate-region-recall-retrain-rerun",
))
DETECTOR_CHECKPOINT = Path(os.getenv(
    "GINGIVITIS_DETECTOR_CHECKPOINT", TWO_STAGE_DIR / "detector_best.pt",
))
CLASSIFIER_CHECKPOINT = Path(os.getenv(
    "GINGIVITIS_CLASSIFIER_CHECKPOINT", TWO_STAGE_DIR / "classifier_best.pt",
))
YOLO_REGION_DIR = Path(os.getenv(
    "GINGIVITIS_YOLO_REGION_DIR",
    PROJECT_ROOT / "artifacts" / "gingivitis-detection" / "candidate-yolo-region-v2",
))
YOLO_REGION_CHECKPOINT = Path(os.getenv(
    "GINGIVITIS_YOLO_REGION_CHECKPOINT", YOLO_REGION_DIR / "training" / "weights" / "best.pt",
))
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "gingivitis-detection" /
    "pilot-20260930-01" / "best.pt"
)
# Preserve the original export for inventory scripts and legacy overrides.
CHECKPOINT = Path(os.getenv("GINGIVITIS_CHECKPOINT", DEFAULT_CHECKPOINT))
MODEL_VARIANT = os.getenv("GINGIVITIS_MODEL_VARIANT", "two_stage_v5").strip().lower()
LEGACY_CONFIDENCE_THRESHOLD = float(os.getenv("GINGIVITIS_CONFIDENCE_THRESHOLD", "0.45"))
GRADE_CONFIDENCE_THRESHOLD = float(os.getenv("GINGIVITIS_GRADE_CONFIDENCE_THRESHOLD", "0.50"))
# The class-agnostic detector is the default because its frozen Validation
# audit retained more annotated gingival regions than the YOLO candidate. This
# is a review operating point, not a clinical calibration; deployments may
# explicitly override it.
DEFAULT_REGION_CONFIDENCE_THRESHOLD = float(os.getenv("GINGIVITIS_REGION_CONFIDENCE_THRESHOLD", "0.50"))
# YOLO confidence values are calibrated independently from Faster R-CNN.  The
# candidate's review display uses a lower operating point so image resizing at
# upload does not suppress every region; deployments may override this value.
YOLO_REGION_CONFIDENCE_THRESHOLD = float(os.getenv("GINGIVITIS_YOLO_REGION_CONFIDENCE_THRESHOLD", "0.20"))
CROP_SIZE = 160
CROP_PADDING = 0.10

CATEGORY_NAMES = {
    0: "no visible inflammation",
    1: "mild visible inflammation",
    2: "moderate visible inflammation",
    3: "moderate-to-marked visible inflammation",
    4: "marked visible inflammation",
}


def _rgb_image(original: np.ndarray, decode_max_side: int = 1024) -> Image.Image:
    if original.ndim == 2:
        rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    elif original.shape[2] == 4:
        rgb = cv2.cvtColor(original, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    if max(image.size) > decode_max_side:
        image.thumbnail((decode_max_side, decode_max_side), Image.Resampling.LANCZOS)
    return image


def _crop_regions(
    image: torch.Tensor,
    boxes: torch.Tensor,
    size: int = CROP_SIZE,
    padding: float = CROP_PADDING,
) -> tuple[torch.Tensor, list[tuple[int, int, int, int]]]:
    """Create classifier crops using the connected-evaluation geometry."""
    _, height, width = image.shape
    crops: list[torch.Tensor] = []
    geometry: list[tuple[int, int, int, int]] = []
    for raw in boxes:
        x1, y1, x2, y2 = (float(value) for value in raw)
        pad_x, pad_y = (x2-x1)*padding, (y2-y1)*padding
        left, top = max(0, int(x1-pad_x)), max(0, int(y1-pad_y))
        right = min(width, int(np.ceil(x2+pad_x)))
        bottom = min(height, int(np.ceil(y2+pad_y)))
        if right <= left or bottom <= top:
            continue
        crop = image[:, top:bottom, left:right].unsqueeze(0)
        crops.append(F.interpolate(crop, (size, size), mode="bilinear", align_corners=False)[0])
        geometry.append((left, top, right, bottom))
    empty = torch.empty((0, 3, size, size), dtype=image.dtype, device=image.device)
    return (torch.stack(crops) if crops else empty), geometry


def _grade_fields(
    grade: int,
    region_confidence: float,
    grade_probabilities: list[float],
    threshold: float,
) -> dict[str, Any]:
    grade_confidence = float(grade_probabilities[grade])
    accepted = grade_confidence >= threshold
    return {
        "class_id": grade if accepted else None,
        "label": MGI_NAMES[grade] if accepted else None,
        "category": CATEGORY_NAMES[grade] if accepted else "MGI grade uncertain",
        "grade_status": "available" if accepted else "uncertain",
        "candidate_class_id": grade,
        "candidate_label": MGI_NAMES[grade],
        "confidence": region_confidence * grade_confidence,
        "region_confidence": region_confidence,
        "grade_confidence": grade_confidence,
        "grade_probabilities": {
            MGI_NAMES[index]: float(value) for index, value in enumerate(grade_probabilities)
        },
    }


class GingivitisInferenceService:
    def __init__(self) -> None:
        self._detector = None
        self._yolo = None
        self._classifier = None
        self._model = None  # legacy fallback
        self._device = torch.device("cpu")
        self._config: dict[str, Any] = {}
        self._error: str | None = None
        self._fallback_reason: str | None = None
        self._active_variant: str | None = None
        self._region_threshold = 0.70
        self._lock = Lock()

    def _load(self) -> None:
        if self._active_variant is not None or self._error is not None:
            return
        with self._lock:
            if self._active_variant is not None or self._error is not None:
                return
            if MODEL_VARIANT not in {"yolo_region_v1", "two_stage_v5", "legacy"}:
                self._error = f"Unsupported GINGIVITIS_MODEL_VARIANT: {MODEL_VARIANT}"
                return
            if MODEL_VARIANT == "yolo_region_v1":
                try:
                    self._load_yolo_region()
                    return
                except Exception as exc:
                    self._fallback_reason = f"YOLO region checkpoint unavailable: {type(exc).__name__}: {exc}"
            if MODEL_VARIANT == "two_stage_v5":
                try:
                    self._load_two_stage()
                    return
                except Exception as exc:
                    self._fallback_reason = f"Two-stage checkpoint unavailable: {type(exc).__name__}: {exc}"
            if MODEL_VARIANT == "yolo_region_v1":
                try:
                    self._load_two_stage()
                    return
                except Exception as exc:
                    self._fallback_reason = "; ".join((self._fallback_reason, f"Two-stage checkpoint unavailable: {type(exc).__name__}: {exc}"))
            try:
                self._load_legacy()
            except Exception as exc:
                legacy_error = f"Legacy checkpoint unavailable: {type(exc).__name__}: {exc}"
                self._error = "; ".join(value for value in (self._fallback_reason, legacy_error) if value)

    def _load_two_stage(self) -> None:
        if not DETECTOR_CHECKPOINT.is_file():
            raise FileNotFoundError(DETECTOR_CHECKPOINT)
        if not CLASSIFIER_CHECKPOINT.is_file():
            raise FileNotFoundError(CLASSIFIER_CHECKPOINT)
        detector_payload = torch.load(DETECTOR_CHECKPOINT, map_location="cpu", weights_only=False)
        classifier_payload = torch.load(CLASSIFIER_CHECKPOINT, map_location="cpu", weights_only=False)
        detector_config = dict(detector_payload.get("config", {}))
        classifier_config = dict(classifier_payload.get("config", {}))
        if detector_config.get("test_split_used") is not False or classifier_config.get("test_split_used") is not False:
            raise ValueError("Two-stage checkpoints must record test_split_used=false")
        classifier = self._load_classifier(classifier_payload)
        detector = create_region_detector(False, 512, 768)
        detector.load_state_dict(detector_payload["model_state"], strict=True)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._detector = detector.to(self._device).eval()
        self._classifier = classifier.to(self._device).eval()
        self._region_threshold = DEFAULT_REGION_CONFIDENCE_THRESHOLD
        self._config = {"detector": detector_config, "classifier": classifier_config}
        self._active_variant = "two_stage_v5_resnet18"

    def _load_classifier(self, payload: dict[str, Any]) -> OrdinalMGIClassifier:
        config = dict(payload.get("config", {}))
        if config.get("test_split_used") is not False:
            raise ValueError("MGI classifier checkpoint must record test_split_used=false")
        backbone = str(config.get("classifier_backbone", "resnet18"))
        if backbone != "resnet18":
            raise ValueError(f"Expected ResNet-18 classifier, received {backbone}")
        classifier = OrdinalMGIClassifier(False, backbone)
        classifier.load_state_dict(payload["model_state"], strict=True)
        return classifier

    def _load_yolo_region(self) -> None:
        """Load the isolated YOLO region candidate plus the existing MGI grader."""
        if not YOLO_REGION_CHECKPOINT.is_file():
            raise FileNotFoundError(YOLO_REGION_CHECKPOINT)
        if not CLASSIFIER_CHECKPOINT.is_file():
            raise FileNotFoundError(CLASSIFIER_CHECKPOINT)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is required for the YOLO region detector") from exc
        classifier_payload = torch.load(CLASSIFIER_CHECKPOINT, map_location="cpu", weights_only=False)
        classifier = self._load_classifier(classifier_payload)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._yolo = YOLO(str(YOLO_REGION_CHECKPOINT))
        self._classifier = classifier.to(self._device).eval()
        self._region_threshold = YOLO_REGION_CONFIDENCE_THRESHOLD
        self._config = {
            "detector_checkpoint": str(YOLO_REGION_CHECKPOINT),
            "classifier": dict(classifier_payload.get("config", {})),
            "test_split_used": False,
        }
        self._active_variant = "yolo11n_region_resnet18"

    def _load_legacy(self) -> None:
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(CHECKPOINT)
        payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        config = dict(payload.get("config", {}))
        model = create_model(
            pretrained=False,
            min_size=int(config.get("min_size", 512)),
            max_size=int(config.get("max_size", 768)),
        )
        model.load_state_dict(payload["model_state"], strict=True)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model.to(self._device).eval()
        self._config = config
        self._region_threshold = LEGACY_CONFIDENCE_THRESHOLD
        self._active_variant = "legacy_categorical_epoch5"

    def _two_stage_forward(self, original: np.ndarray) -> tuple[
        Image.Image, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        list[tuple[int, int, int, int]], dict[str, torch.Tensor],
    ]:
        assert self._detector is not None and self._classifier is not None
        image = _rgb_image(original)
        tensor = pil_to_tensor(image).float().div_(255.0).to(self._device)
        with torch.inference_mode():
            output = self._detector([tensor])[0]
            keep = output["scores"] >= self._region_threshold
            boxes = output["boxes"][keep]
            scores = output["scores"][keep]
            crops, geometry = _crop_regions(tensor, boxes)
            classifier_output = self._classifier(crops) if len(crops) else {
                "category_logits": torch.empty((0, 5), device=self._device),
                "ordinal_logits": torch.empty((0, 4), device=self._device),
            }
            grades = self._classifier.decode(classifier_output) if len(crops) else torch.empty(
                0, dtype=torch.long, device=self._device,
            )
        return image, tensor, boxes, scores, grades, geometry, classifier_output

    def _yolo_region_forward(self, original: np.ndarray) -> tuple[
        Image.Image, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        list[tuple[int, int, int, int]], dict[str, torch.Tensor],
    ]:
        assert self._yolo is not None and self._classifier is not None
        image = _rgb_image(original)
        tensor = pil_to_tensor(image).float().div_(255.0).to(self._device)
        device_arg: int | str = 0 if self._device.type == "cuda" else "cpu"
        with torch.inference_mode():
            result = self._yolo.predict(
                source=np.asarray(image), conf=self._region_threshold, iou=0.7,
                device=device_arg, verbose=False,
            )[0]
            yolo_boxes = result.boxes
            boxes = yolo_boxes.xyxy.to(self._device) if yolo_boxes is not None else torch.empty((0, 4), device=self._device)
            scores = yolo_boxes.conf.to(self._device) if yolo_boxes is not None else torch.empty(0, device=self._device)
            crops, geometry = _crop_regions(tensor, boxes)
            classifier_output = self._classifier(crops) if len(crops) else {
                "category_logits": torch.empty((0, 5), device=self._device),
                "ordinal_logits": torch.empty((0, 4), device=self._device),
            }
            grades = self._classifier.decode(classifier_output) if len(crops) else torch.empty(
                0, dtype=torch.long, device=self._device,
            )
        return image, tensor, boxes, scores, grades, geometry, classifier_output

    def predict(self, image_id: str, original: np.ndarray) -> dict[str, Any]:
        self._load()
        height, width = original.shape[:2]
        base = {
            "image_id": image_id,
            "task": "gingivitis_intraoral_photo_screening",
            "model_variant": self._active_variant,
            "confidence_threshold": self._region_threshold,
            "grade_confidence_threshold": GRADE_CONFIDENCE_THRESHOLD,
            "grade_threshold_status": "provisional_validation_facing_not_clinically_calibrated",
            "width": width,
            "height": height,
            "expected_input": "frontal color intraoral photograph",
        }
        if self._active_variant is None:
            return {**base, "model_status": "unavailable", "model_version": "unavailable",
                    "model_error": self._error, "detections": []}
        if self._active_variant == "legacy_categorical_epoch5":
            return self._predict_legacy(base, original)

        if self._active_variant == "yolo11n_region_resnet18":
            image, _tensor, boxes, scores, grades, _geometry, values = self._yolo_region_forward(original)
        else:
            image, _tensor, boxes, scores, grades, _geometry, values = self._two_stage_forward(original)
        probabilities = values["category_logits"].softmax(1).detach().cpu()
        scale_x, scale_y = width/image.width, height/image.height
        detections: list[dict[str, Any]] = []
        for index, (box, score, grade) in enumerate(zip(
            boxes.detach().cpu(), scores.detach().cpu(), grades.detach().cpu(),
        )):
            x1, y1, x2, y2 = (float(value) for value in box)
            fields = _grade_fields(
                int(grade), float(score), probabilities[index].tolist(), GRADE_CONFIDENCE_THRESHOLD,
            )
            detections.append({
                "detection_id": index+1,
                "bbox": [x1*scale_x, y1*scale_y, x2*scale_x, y2*scale_y],
                **fields,
            })
        available = [item for item in detections if item["grade_status"] == "available"]
        highest = max(available, key=lambda item: int(item["class_id"]), default=None)
        return {
            **base,
            "model_status": "available",
            "model_version": (
                "gingivitis-yolo11n-region-resnet18-validation-candidate"
                if self._active_variant == "yolo11n_region_resnet18"
                else "gingivitis-two-stage-v5-resnet18-validation-promoted"
            ),
            "device": self._device.type,
            "fallback_reason": self._fallback_reason,
            "detections": detections,
            "summary": {
                "detection_count": len(detections),
                "graded_detection_count": len(available),
                "uncertain_grade_count": len(detections)-len(available),
                "highest_visible_mgi": highest["label"] if highest else None,
                "highest_visible_category": highest["category"] if highest else None,
            },
            "screening_wording": (
                "Visible gingival regions were detected; low-confidence grades are withheld."
                if detections else "No gingival region passed the model confidence threshold."
            ),
            "recommendation": "Professional dental examination is recommended.",
            "limitations": [
                "Research prototype trained on frontal intraoral photographs; it is not intended for radiographs.",
                "MGI categories are model estimates and not a definitive diagnosis.",
                "The grade-confidence threshold is provisional and is not clinically calibrated.",
                "Connected validation recall for MGI0 was zero; an uncertain or absent MGI0 output does not establish health.",
            ],
        }

    def _predict_legacy(self, base: dict[str, Any], original: np.ndarray) -> dict[str, Any]:
        assert self._model is not None
        height, width = original.shape[:2]
        image = _rgb_image(original, int(self._config.get("decode_max_side", 1024)))
        tensor = pil_to_tensor(image).float().div_(255.0).to(self._device)
        with torch.inference_mode():
            output = self._model([tensor])[0]
        scale_x, scale_y = width/image.width, height/image.height
        detections = []
        for box, label, score in zip(output["boxes"].cpu(), output["labels"].cpu(), output["scores"].cpu()):
            confidence, class_id = float(score), int(label)
            if confidence < LEGACY_CONFIDENCE_THRESHOLD or class_id not in CLASS_NAMES:
                continue
            x1, y1, x2, y2 = (float(value) for value in box)
            grade = class_id-1
            detections.append({
                "detection_id": len(detections)+1,
                "bbox": [x1*scale_x, y1*scale_y, x2*scale_x, y2*scale_y],
                "class_id": grade,
                "label": CLASS_NAMES[class_id],
                "category": CATEGORY_NAMES[grade],
                "grade_status": "legacy_joint_score",
                "candidate_class_id": grade,
                "candidate_label": CLASS_NAMES[class_id],
                "confidence": confidence,
            })
        highest = max(detections, key=lambda item: int(item["class_id"]), default=None)
        return {
            **base,
            "model_status": "available",
            "model_version": "gingivitis-fasterrcnn-r50fpnv2-categorical-epoch5-fallback",
            "device": self._device.type,
            "fallback_reason": self._fallback_reason,
            "detections": detections,
            "summary": {
                "detection_count": len(detections),
                "graded_detection_count": len(detections),
                "uncertain_grade_count": 0,
                "highest_visible_mgi": highest["label"] if highest else None,
                "highest_visible_category": highest["category"] if highest else None,
            },
            "screening_wording": "Legacy fallback output; two-stage grading was unavailable.",
            "recommendation": "Professional dental examination is recommended.",
            "limitations": [
                "The promoted two-stage model was unavailable, so this response uses the weaker legacy categorical detector.",
                "The legacy score does not separate region confidence from MGI-grade confidence.",
                "MGI categories are model estimates and not a definitive diagnosis.",
            ],
        }

    def gradcam(self, original: np.ndarray, detection_id: int) -> dict[str, Any]:
        """Explain one selected Stage-2 MGI crop and render only inside its box."""
        self._load()
        if self._active_variant not in {"two_stage_v5_resnet18", "yolo11n_region_resnet18"} or self._classifier is None:
            return {"status": "unavailable", "detection_id": detection_id,
                    "reason": "ROI-specific Grad-CAM requires the two-stage model."}
        if detection_id < 1:
            return {"status": "unavailable", "detection_id": detection_id,
                    "reason": "detection_id must be at least 1."}
        image = _rgb_image(original)
        tensor = pil_to_tensor(image).float().div_(255.0).to(self._device)
        # Use no_grad rather than inference_mode: the selected crop is reused
        # immediately in the classifier's gradient-tracked Grad-CAM pass.
        with torch.no_grad():
            if self._active_variant == "yolo11n_region_resnet18":
                assert self._yolo is not None
                device_arg: int | str = 0 if self._device.type == "cuda" else "cpu"
                result = self._yolo.predict(source=np.asarray(image), conf=self._region_threshold,
                                            iou=0.7, device=device_arg, verbose=False)[0]
                yolo_boxes = result.boxes
                boxes = yolo_boxes.xyxy.to(self._device) if yolo_boxes is not None else torch.empty((0, 4), device=self._device)
                scores = yolo_boxes.conf.to(self._device) if yolo_boxes is not None else torch.empty(0, device=self._device)
            else:
                assert self._detector is not None
                output = self._detector([tensor])[0]
                keep = output["scores"] >= self._region_threshold
                boxes, scores = output["boxes"][keep], output["scores"][keep]
            crops, geometry = _crop_regions(tensor, boxes)
        index = detection_id-1
        if index >= len(crops):
            return {"status": "unavailable", "detection_id": detection_id,
                    "reason": "The requested detection was not produced at the configured region threshold."}

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []
        target_layer = self._classifier.backbone.layer4

        def save_activation(_module, _inputs, value):
            activations.append(value.detach())

        def save_gradient(_module, _grad_inputs, grad_outputs):
            if grad_outputs and grad_outputs[0] is not None:
                gradients.append(grad_outputs[0].detach())

        forward_handle = target_layer.register_forward_hook(save_activation)
        backward_handle = target_layer.register_full_backward_hook(save_gradient)
        try:
            self._classifier.zero_grad(set_to_none=True)
            values = self._classifier(crops[index:index+1])
            grade = int(self._classifier.decode(values)[0])
            probability = values["category_logits"].softmax(1)[0, grade]
            values["category_logits"][0, grade].backward()
            if not activations or not gradients:
                return {"status": "unavailable", "detection_id": detection_id,
                        "reason": "The classifier feature map did not expose gradients."}
            activation, gradient = activations[-1], gradients[-1]
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights*activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, (CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=False)[0, 0]
            cam = cam.cpu().numpy()
            low, high = float(cam.min()), float(cam.max())
            if high <= low:
                return {"status": "unavailable", "detection_id": detection_id,
                        "reason": "The ROI Grad-CAM response was flat."}
            cam = np.uint8(np.clip((cam-low)/(high-low), 0, 1)*255)
            left, top, right, bottom = geometry[index]
            region_cam = cv2.resize(cam, (right-left, bottom-top), interpolation=cv2.INTER_LINEAR)
            heatmap = cv2.applyColorMap(region_cam, cv2.COLORMAP_JET)
            base = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            overlay = base.copy()
            x1, y1, x2, y2 = (int(round(float(value))) for value in boxes[index].detach().cpu())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.width, x2), min(image.height, y2)
            local = cv2.addWeighted(base[top:bottom, left:right], 0.55, heatmap, 0.45, 0)
            mask = np.zeros((bottom-top, right-left), dtype=bool)
            mask[max(0, y1-top):max(0, y2-top), max(0, x1-left):max(0, x2-left)] = True
            overlay_region = overlay[top:bottom, left:right]
            overlay_region[mask] = local[mask]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)
            ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                return {"status": "unavailable", "detection_id": detection_id,
                        "reason": "ROI Grad-CAM overlay encoding failed."}
            scale_x, scale_y = original.shape[1]/image.width, original.shape[0]/image.height
            return {
                "status": "available",
                "detection_id": detection_id,
                "target_label": MGI_NAMES[grade],
                "grade_confidence": float(probability.detach().cpu()),
                "region_confidence": float(scores[index].detach().cpu()),
                "bbox": [x1*scale_x, y1*scale_y, x2*scale_x, y2*scale_y],
                "image_width": image.width,
                "image_height": image.height,
                "overlay_url": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
                "scope": "ROI-specific Grad-CAM for the selected Stage-2 MGI crop; not a lesion boundary or diagnosis.",
            }
        except Exception as exc:
            return {"status": "unavailable", "detection_id": detection_id,
                    "reason": f"ROI Grad-CAM failed: {exc}"}
        finally:
            forward_handle.remove()
            backward_handle.remove()
            self._classifier.zero_grad(set_to_none=True)


service = GingivitisInferenceService()
