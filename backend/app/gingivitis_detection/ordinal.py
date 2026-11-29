from __future__ import annotations
#ordinal.py/gingivitis_detection
import torch
import torch.nn.functional as functional
import torchvision.models.detection.roi_heads as roi_heads


_ORIGINAL_FASTRCNN_LOSS = roi_heads.fastrcnn_loss


def ordinal_distance_loss(class_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 distance between expected and true MGI rank for foreground ROIs."""
    foreground = labels > 0
    if not bool(foreground.any()):
        return class_logits.sum() * 0.0
    severity_logits = class_logits[foreground, 1:]
    probabilities = severity_logits.softmax(dim=1)
    ranks = torch.arange(5, device=class_logits.device, dtype=class_logits.dtype)
    expected_rank = (probabilities * ranks).sum(dim=1)
    true_rank = labels[foreground].to(class_logits.dtype) - 1.0
    return functional.smooth_l1_loss(expected_rank, true_rank)


def install_ordinal_loss(weight: float) -> None:
    """Install an isolated-process Faster R-CNN loss with an ordinal auxiliary term."""
    if weight <= 0:
        roi_heads.fastrcnn_loss = _ORIGINAL_FASTRCNN_LOSS
        return

    def ordinal_fastrcnn_loss(class_logits, box_regression, labels, regression_targets):
        categorical_loss, box_loss = _ORIGINAL_FASTRCNN_LOSS(
            class_logits, box_regression, labels, regression_targets
        )
        concatenated_labels = torch.cat(labels, dim=0)
        distance_loss = ordinal_distance_loss(class_logits, concatenated_labels)
        return categorical_loss + weight * distance_loss, box_loss

    roi_heads.fastrcnn_loss = ordinal_fastrcnn_loss
