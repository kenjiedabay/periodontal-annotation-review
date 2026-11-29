"""Conservative visual screening for supported dental image modalities.

This is an intake guard, not a diagnostic model.  It distinguishes the two
modalities supported by the application from obviously unrelated images using
auditable colour and contrast measurements.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class IntakeResult:
    valid: bool
    modality: str | None
    reason: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {"valid": self.valid, "modality": self.modality, "reason": self.reason}


INVALID_IMAGE_REASON = "Invalid image. Please upload a periapical or panoramic radiograph, or an intraoral photograph."


def classify_dental_image(image: np.ndarray) -> IntakeResult:
    """Classify a decoded image as periapical, panoramic, intraoral, or unsupported.

    Periapical radiographs have nearly identical colour channels and useful
    intensity variation.  Intraoral photographs contain a substantial warm
    red/pink tissue region together with brighter, low-saturation tooth pixels.
    Deliberately ambiguous images are rejected instead of being routed to an
    incompatible research model.
    """
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 64:
        return IntakeResult(False, None, INVALID_IMAGE_REASON)

    if image.ndim == 2:
        gray = image
        channel_delta = 0.0
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        channel_delta = float(np.mean(np.max(bgr, axis=2) - np.min(bgr, axis=2)))

    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    edge_density = float(np.mean(cv2.Canny(gray, 45, 135) > 0))

    # X-rays may arrive encoded as RGB even though their channels are visually
    # monochrome. Flat scans/placeholders are excluded by contrast and edges.
    if channel_delta <= 10.0 and contrast >= 55.0 and edge_density >= 0.0008:
        height, width = gray.shape[:2]
        # Panoramic radiographs have a materially wider field of view than
        # periapicals.  This is only routing, never a clinical classification.
        if width / height >= 1.45:
            return IntakeResult(True, "panoramic")
        return IntakeResult(True, "periapical")

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    warm_tissue = (((hue <= 16) | (hue >= 165)) & (saturation >= 45) & (value >= 35))
    tooth_like = (saturation <= 105) & (value >= 135)
    warm_ratio = float(np.mean(warm_tissue))
    tooth_ratio = float(np.mean(tooth_like))

    if channel_delta >= 12.0 and warm_ratio >= 0.10 and tooth_ratio >= 0.025 and contrast >= 55.0 and edge_density >= 0.0008:
        return IntakeResult(True, "intraoral")

    return IntakeResult(False, None, INVALID_IMAGE_REASON)
