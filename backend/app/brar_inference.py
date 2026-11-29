"""Inference adapter for the frozen BRAR ordinal panoramic checkpoint.

The output is deliberately image-level and research-only.  It does not create
tooth-level measurements or a clinical periodontal diagnosis.
"""
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "brar_holdout_ordinal_second_test_exposure_2026-10-30" / "best.pt"
MODEL_VERSION = "brar_ordinal_holdout_second_test_exposure_2026-10-30"


def _build_model() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(True), nn.Dropout(0.3), nn.Linear(128, 2))
    return model


class BrarInferenceService:
    def __init__(self) -> None:
        self._model: nn.Module | None = None
        self._device: torch.device | None = None
        self._config: dict[str, Any] = {}
        self._error: str | None = None

    def is_available(self) -> bool:
        return CHECKPOINT.is_file()

    def _load(self) -> None:
        if self._model is not None or self._error is not None:
            return
        if not self.is_available():
            self._error = f"Checkpoint not found: {CHECKPOINT}"
            return
        try:
            payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
            config = payload.get("config", {})
            if config.get("loss") != "ordinal" or (config.get("height"), config.get("width")) != (384, 768):
                raise ValueError("Checkpoint configuration is not the frozen ordinal 384x768 BRAR recipe")
            model = _build_model()
            model.load_state_dict(payload["model"], strict=True)
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model = model.to(self._device).eval()
            self._config = config
        except Exception as exc:  # surfaced as an explicit unavailable result
            self._error = str(exc)

    @staticmethod
    def _tensor(image: np.ndarray) -> torch.Tensor:
        gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        resized = Image.fromarray(gray).resize((768, 384), Image.Resampling.BILINEAR)
        tensor = T.ToTensor()(resized).repeat(3, 1, 1)
        return T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(tensor).unsqueeze(0)

    @torch.no_grad()
    def predict(self, image_id: str, image: np.ndarray) -> dict[str, Any]:
        self._load()
        if self._model is None or self._device is None:
            return {"image_id": image_id, "model_status": "unavailable", "model_version": MODEL_VERSION, "model_error": self._error or "Unknown model error"}
        logits = self._model(self._tensor(image).to(self._device))
        gates = torch.sigmoid(logits)[0]
        probabilities = torch.stack((1 - gates[0], (gates[0] - gates[1]).clamp(min=0), gates[1]))
        probabilities = probabilities / probabilities.sum().clamp(min=1e-8)
        level = int((gates > 0.5).sum().item()) + 1
        values = [float(value) for value in probabilities.cpu()]
        return {
            "image_id": image_id,
            "model_status": "available",
            "model_version": MODEL_VERSION,
            "task": "image_level_panoramic_brar_estimate",
            "input": {"modality": "panoramic", "width": int(image.shape[1]), "height": int(image.shape[0])},
            "prediction": {"level": level, "confidence": max(values), "probabilities": {"level_1": values[0], "level_2": values[1], "level_3": values[2]}},
            "limitations": [
                "This is an experimental whole-panoramic image-level BRAR estimate.",
                "It is not a per-tooth bone-loss measurement, periodontal diagnosis, stage, grade, or treatment recommendation.",
                "The model has no patient-level grouping verification and the recorded holdout was a second test exposure.",
            ],
        }


service = BrarInferenceService()
