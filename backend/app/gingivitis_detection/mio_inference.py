"""Inference for the separate research-only MIO whole-image classifier."""
from __future__ import annotations

import os
import base64
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import torch
from torchvision.models import resnet18
from torchvision.transforms import functional as TF

from .mio_pretrain import CLASSES, MEAN, STD

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = Path(os.getenv("MIO_CHECKPOINT", ROOT / "backend" / "artifacts" / "mio-pretrain-v1-clean" / "mio_encoder_best.pt"))


class MIOInferenceService:
    def __init__(self) -> None:
        self._model = None; self._error: str | None = None; self._device = torch.device("cpu"); self._lock = Lock()

    def _load(self) -> None:
        if self._model is not None or self._error is not None: return
        with self._lock:
            if self._model is not None or self._error is not None: return
            try:
                payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
                if payload.get("config", {}).get("task") != "MIO three-class whole-image encoder pretraining":
                    raise ValueError("checkpoint is not an MIO pretraining model")
                model = resnet18(weights=None); model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
                model.load_state_dict(payload["model_state"], strict=True)
                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self._model = model.to(self._device).eval()
            except Exception as exc: self._error = f"{type(exc).__name__}: {exc}"

    def predict(self, image_id: str, original) -> dict[str, Any]:
        self._load()
        base = {"image_id": image_id, "task": "mio_three_class_whole_image_research_screen",
                "model_status": "available" if self._model is not None else "unavailable",
                "model_version": "mio-pretrain-v1-clean-resnet18", "labels": list(CLASSES),
                "limitations": ["Whole-image folder-label experiment; not an MGI grade or region-level finding.",
                                "Not a clinical diagnosis, staging, prognosis, or treatment recommendation."]}
        if self._model is None: return {**base, "model_error": self._error}
        rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB) if original.ndim == 2 else cv2.cvtColor(original, cv2.COLOR_BGRA2RGB if original.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        image = TF.resize(TF.to_tensor(rgb), [224, 224], antialias=True)
        tensor = TF.normalize(image, MEAN, STD).unsqueeze(0).to(self._device)
        with torch.inference_mode(): probabilities = self._model(tensor).softmax(1)[0].cpu().tolist()
        index = int(torch.tensor(probabilities).argmax())
        return {**base, "prediction": {"label": CLASSES[index], "confidence": float(probabilities[index]),
                                         "probabilities": {label: float(probabilities[i]) for i, label in enumerate(CLASSES)}}}

    def gradcam(self, image_id: str, original) -> dict[str, Any]:
        """Whole-image Grad-CAM for the predicted MIO class, never a lesion map."""
        self._load()
        base = {"image_id": image_id, "model_version": "mio-pretrain-v1-clean-resnet18",
                "status": "unavailable", "scope": "Whole-image MIO attention; not a lesion boundary or diagnosis."}
        if self._model is None:
            return {**base, "reason": self._error or "MIO model unavailable"}
        if original.ndim == 2:
            rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
        elif original.shape[2] == 4:
            rgb = cv2.cvtColor(original, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        image = TF.resize(TF.to_tensor(rgb), [224, 224], antialias=True)
        tensor = TF.normalize(image, MEAN, STD).unsqueeze(0).to(self._device)
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def save_activation(_module, _inputs, value):
            activations.append(value.detach())

        def save_gradient(_module, _inputs, outputs):
            if outputs and outputs[0] is not None:
                gradients.append(outputs[0].detach())

        forward_handle = self._model.layer4.register_forward_hook(save_activation)
        backward_handle = self._model.layer4.register_full_backward_hook(save_gradient)
        try:
            self._model.zero_grad(set_to_none=True)
            logits = self._model(tensor)
            index = int(logits.argmax(1)[0])
            probability = float(logits.softmax(1)[0, index].detach().cpu())
            logits[0, index].backward()
            if not activations or not gradients:
                return {**base, "reason": "MIO feature map did not expose gradients."}
            weights = gradients[-1].mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activations[-1]).sum(dim=1, keepdim=True))
            cam = torch.nn.functional.interpolate(cam, size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0]
            cam = cam.detach().cpu().numpy()
            low, high = float(cam.min()), float(cam.max())
            if high <= low:
                return {**base, "reason": "MIO Grad-CAM response was flat."}
            heatmap = cv2.applyColorMap(
                ((cam - low) / (high - low) * 255).clip(0, 255).astype("uint8"), cv2.COLORMAP_JET,
            )
            overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.55, heatmap, 0.45, 0)
            ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                return {**base, "reason": "MIO Grad-CAM overlay encoding failed."}
            return {**base, "status": "available", "target_label": CLASSES[index],
                    "confidence": probability,
                    "overlay_url": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")}
        except Exception as exc:
            return {**base, "reason": f"MIO Grad-CAM failed: {type(exc).__name__}: {exc}"}
        finally:
            forward_handle.remove()
            backward_handle.remove()
            self._model.zero_grad(set_to_none=True)


service = MIOInferenceService()
