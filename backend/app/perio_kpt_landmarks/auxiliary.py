"""Experimental anatomical auxiliary head; existing checkpoints are untouched."""
from __future__ import annotations
#auxiliary.py/perio_kpt_landmarks
import torch
from torch import nn

from .model import PerioLandmarkNet
from .schema import rbl_indices


ANATOMICAL_FEATURE_DIM = 43


class PerioLandmarkAuxNet(nn.Module):
    """Heatmap model plus geometry prediction from its heatmap representation.

    The auxiliary head receives predicted heatmaps, not ground-truth features,
    so it cannot leak target landmark coordinates into the image model.
    """

    def __init__(self, channels: int = 11, feature_dim: int = ANATOMICAL_FEATURE_DIM):
        super().__init__()
        self.landmark = PerioLandmarkNet(channels)
        self.geometry = nn.Sequential(
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            nn.Linear(channels * 64, 128), nn.ReLU(inplace=True),
            nn.Linear(128, feature_dim),
        )

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        heatmaps = self.landmark(image)
        return {"heatmaps": heatmaps, "anatomical_features": self.geometry(heatmaps.sigmoid())}


def anatomical_auxiliary_loss(predicted: torch.Tensor, target: torch.Tensor,
                               weight: float = 0.05) -> torch.Tensor:
    if predicted.shape != target.shape:
        raise ValueError("auxiliary feature shapes differ")
    return weight * torch.nn.functional.smooth_l1_loss(predicted, target)


def anatomical_consistency_loss(logits: torch.Tensor, availability: torch.Tensor,
                                class_ids: torch.Tensor, weight: float = 0.05) -> torch.Tensor:
    """Differentiable CEJ->bone->root ordering and mesial/distal separation loss."""
    batch, channels, height, width = logits.shape
    probability = logits.sigmoid().flatten(2)
    probability = probability / probability.sum(dim=2, keepdim=True).clamp_min(1e-6)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=logits.device, dtype=logits.dtype),
        torch.arange(width, device=logits.device, dtype=logits.dtype), indexing="ij",
    )
    coordinates = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    points = torch.einsum("bcn,nk->bck", probability, coordinates)
    penalties = []
    for item in range(batch):
        class_id = int(class_ids[item])
        visible = availability[item].bool()
        for surface in ("mesial", "distal"):
            cej, bone, apex = rbl_indices(class_id, surface)
            if not bool(visible[cej] and visible[bone] and visible[apex]):
                continue
            start, end = points[item, cej], points[item, apex]
            direction = end - start
            denominator = torch.dot(direction, direction).clamp_min(1e-4)
            projection = torch.dot(points[item, bone] - start, direction) / denominator
            penalties.extend([torch.relu(-projection), torch.relu(projection - 1.25)])
        cej_m, cej_d = rbl_indices(class_id, "mesial")[0], rbl_indices(class_id, "distal")[0]
        if bool(visible[cej_m] and visible[cej_d]):
            penalties.append(torch.relu(torch.tensor(4.0, device=logits.device, dtype=logits.dtype)
                                         - torch.linalg.vector_norm(points[item, cej_m] - points[item, cej_d])))
    if not penalties:
        return logits.sum() * 0.0
    return weight * torch.stack(penalties).mean()


def target_guided_anatomical_consistency_loss(
    logits: torch.Tensor,
    target_points: torch.Tensor,
    availability: torch.Tensor,
    class_ids: torch.Tensor,
    valid_content: torch.Tensor | None = None,
    weight: float = 0.01,
) -> torch.Tensor:
    """Stable geometry penalty using target-relative, normalized coordinates.

    Unlike the legacy penalty, this uses spatial softmax (not sigmoid-normalized
    heatmaps), optionally excludes letterbox padding, and derives the allowable
    CEJ-to-root interval from the annotated geometry rather than a fixed pixel
    margin.  It therefore cannot reward a diffuse central prediction or impose
    an arbitrary orientation on a tooth.
    """
    batch, channels, height, width = logits.shape
    # Geometry is kept in float32 so AMP cannot overflow projection gradients.
    logits = logits.float()
    target_points = torch.nan_to_num(target_points.float(), nan=0.0)
    availability = availability.bool()
    scores = logits
    if valid_content is not None:
        scores = scores.masked_fill(~valid_content[:, None].bool(), -20.0)
    probability = torch.softmax(scores.flatten(2), dim=2)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=logits.device, dtype=logits.dtype),
        torch.arange(width, device=logits.device, dtype=logits.dtype), indexing="ij",
    )
    coordinates = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    predicted = torch.einsum("bcn,nk->bck", probability, coordinates)
    penalties = []
    for item in range(batch):
        visible = availability[item].bool()
        for surface in ("mesial", "distal"):
            cej, bone, apex = rbl_indices(int(class_ids[item]), surface)
            if not bool(visible[cej] and visible[bone] and visible[apex]):
                continue
            truth = target_points[item]
            direction = truth[apex] - truth[cej]
            denominator = torch.dot(direction, direction).clamp_min(1.0)
            pred_direction = predicted[item, apex] - predicted[item, cej]
            # A soft-argmax can temporarily place CEJ and root together; the
            # additive floor keeps the projection gradient bounded during AMP.
            pred_projection = torch.dot(predicted[item, bone] - predicted[item, cej], pred_direction) / (torch.dot(pred_direction, pred_direction) + 16.0)
            truth_projection = torch.dot(truth[bone] - truth[cej], direction) / denominator
            penalties.append(torch.abs(pred_projection - truth_projection.detach()))
            penalties.append(torch.relu(-pred_projection))
            penalties.append(torch.relu(pred_projection - 1.0))
    if not penalties:
        return logits.sum() * 0.0
    return weight * torch.nan_to_num(torch.stack(penalties), nan=0.0, posinf=10.0, neginf=10.0).mean()
