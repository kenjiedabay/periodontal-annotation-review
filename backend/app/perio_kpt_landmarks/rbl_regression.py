"""Direct tooth-crop radiographic bone-loss percentage model and targets."""
#rbl_regression.py
from __future__ import annotations

import torch
from torch import nn

from .geometry import calculate_rbl
from .model import PerioLandmarkNet
from .schema import rbl_indices


class PerioRBLRegressor(nn.Module):
    """ResNet-18 image features plus known root class -> mesial/distal RBL%."""

    def __init__(self) -> None:
        super().__init__()
        backbone = PerioLandmarkNet(11)
        self.stem, self.pool = backbone.stem, backbone.pool
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4
        self.head = nn.Sequential(nn.Linear(512 + 3, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(.10), nn.Linear(128, 2))

    def load_v1_encoder(self, checkpoint) -> dict:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["model_state_dict"]
        own = self.state_dict()
        copied = {key: value for key, value in state.items()
                  if key in own and key.startswith(("stem.", "layer1.", "layer2.", "layer3.", "layer4."))}
        if not copied:
            raise ValueError("checkpoint has no compatible V1 encoder weights")
        self.load_state_dict(copied, strict=False)
        return {"source_epoch": payload.get("completed_epoch", payload.get("epoch")),
                "encoder_tensors_loaded": len(copied)}

    def forward(self, image: torch.Tensor, class_id: torch.Tensor) -> torch.Tensor:
        x = self.stem(image)
        x = self.layer1(self.pool(x)); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        root_class = nn.functional.one_hot(class_id.long(), num_classes=3).to(x.dtype)
        # Sigmoid constrains the output to a physically interpretable 0..100%.
        return torch.sigmoid(self.head(torch.cat((x, root_class), dim=1))) * 100.0


def rbl_targets(points: torch.Tensor, availability: torch.Tensor,
                class_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build mesial/distal targets; invalid geometry remains unavailable."""
    target = torch.zeros((len(points), 2), dtype=torch.float32)
    mask = torch.zeros((len(points), 2), dtype=torch.bool)
    for item in range(len(points)):
        raw = [tuple(map(float, point)) if bool(visible) else None
               for point, visible in zip(points[item], availability[item])]
        for surface_index, surface in enumerate(("mesial", "distal")):
            result = calculate_rbl(raw, surface,
                                   indices=rbl_indices(int(class_ids[item]), surface))
            if result["status"] == "assessable":
                target[item, surface_index] = float(result["rbl_percent"])
                mask[item, surface_index] = True
    return target, mask


def masked_rbl_loss(prediction: torch.Tensor, target: torch.Tensor,
                    available: torch.Tensor) -> torch.Tensor:
    if not bool(available.any()):
        return prediction.sum() * 0.0
    # Percentage normalization gives the optimizer a stable 0..1 scale.
    return nn.functional.smooth_l1_loss(prediction[available] / 100.0,
                                        target[available] / 100.0)


RBL_CATEGORY_THRESHOLDS = (15.0, 33.0)


def radiographic_bone_loss_category(value: float) -> str:
    """Research-only RBL band. This is deliberately not a clinical stage."""
    if not 0.0 <= float(value) <= 100.0:
        raise ValueError("RBL percentage must be between 0 and 100")
    if value < RBL_CATEGORY_THRESHOLDS[0]:
        return "mild_radiographic_bone_loss"
    if value <= RBL_CATEGORY_THRESHOLDS[1]:
        return "moderate_radiographic_bone_loss"
    return "advanced_radiographic_bone_loss"


def categorized_rbl(value: float, error_radius: float) -> dict:
    """Categorize only when a calibrated error interval stays in one band."""
    low, high = max(0.0, value-error_radius), min(100.0, value+error_radius)
    category = radiographic_bone_loss_category(value)
    stable = radiographic_bone_loss_category(low) == radiographic_bone_loss_category(high) == category
    return {"rbl_percent": float(value), "category": category if stable else None,
            "best_guess_category": category,
            "status": "acceptable" if stable else "uncertain",
            "uncertainty_interval_percent": [low, high],
            "wording": "bone loss may be present",
            "recommendation": "clinical periodontal examination required",
            "clinical_stage": None}
