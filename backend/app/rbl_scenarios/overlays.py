"""Localized vector overlays only. No radiograph pixels or models are modified."""
from __future__ import annotations

import math
from typing import Literal

from fastapi import APIRouter
from pydantic import Field, model_validator

from .api import (Landmarks, Pixel, ScenarioRoute, StrictModel,
                  DISCLAIMER, load_config, projected_measurement, ASSUMED_ROOT_MIN_MM, ASSUMED_ROOT_MAX_MM)
from .rbl_progression import predict_progression

router = APIRouter(prefix="/analysis/rbl-scenarios", tags=["experimental RBL overlays"], route_class=ScenarioRoute)


class OverlayRootLength(StrictModel):
    value_mm: float = Field(gt=0, le=100, strict=True)
    source: Literal["assumed", "calibrated"]
    reference: str = Field(min_length=1, max_length=500, pattern=r"\S")
    confirmed: bool | None = Field(default=None, strict=True)

    @model_validator(mode="after")
    def calibration_confirmation(self):
        if self.source == "assumed" and not ASSUMED_ROOT_MIN_MM <= self.value_mm <= ASSUMED_ROOT_MAX_MM:
            raise ValueError("Illustrative assumed root length must be between 8 and 25 mm; it is not a patient measurement")
        if self.source == "calibrated" and self.confirmed is not True:
            raise ValueError("Documented physical calibration must be explicitly confirmed")
        return self


class OptionalLandmarks(StrictModel):
    cej: tuple[Pixel, Pixel] | None = None
    crest: tuple[Pixel, Pixel] | None = None
    apex: tuple[Pixel, Pixel] | None = None


class OverlaySurface(StrictModel):
    tooth_id: str = Field(min_length=1, max_length=80)
    surface_id: str = Field(min_length=1, max_length=80)
    rbl_percent: float | None = Field(default=None, ge=0, le=100, strict=True)
    review_status: Literal["reviewer_confirmed", "automatic_gates_passed", "unreviewed"] = "unreviewed"
    landmark_reliability: Literal["acceptable", "uncertain", "missing"] = "missing"
    reviewer_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"\S")
    landmarks: OptionalLandmarks | None = None
    root_length: OverlayRootLength | None = None


class OverlayRequest(StrictModel):
    image_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    width: int = Field(gt=0, strict=True)
    height: int = Field(gt=0, strict=True)
    follow_up_months: int = Field(ge=0, le=60, strict=True)
    surfaces: list[OverlaySurface] = Field(max_length=128)

    @model_validator(mode="after")
    def check_image_and_ids(self):
        if self.width * self.height > 40_000_000:
            raise ValueError("Image exceeds 40 million pixels")
        ids = [(s.tooth_id, s.surface_id) for s in self.surfaces]
        if len(set(ids)) != len(ids):
            raise ValueError("Each tooth/surface identity must be unique")
        return self


def crest_projection(landmarks: Landmarks, baseline_percent: float, annual_mm: float,
                     root_mm: float, months: int) -> dict:
    """Move crest parallel to its CEJ-apex axis, keeping its lateral offset.

    Increment in root fractions = (mm/year * years) / root_mm. The fraction is
    bounded by the remaining axial root length. At the cap the crest is in the
    plane through the apex, rather than extrapolated past it or snapped sideways.
    Work at full precision: the numerical API rounds for display only.
    """
    measured = projected_measurement(landmarks)
    if abs(measured["rbl_percent"] - baseline_percent) > 0.05:
        raise ValueError("baseline_landmark_mismatch")
    root = [a - c for a, c in zip(landmarks.apex, landmarks.cej)]
    current_fraction = measured["rbl_percent"] / 100
    requested_fraction = (annual_mm * (months / 12)) / root_mm
    remaining = max(0.0, min(1 - current_fraction, 1 - baseline_percent / 100))
    change = max(0.0, min(requested_fraction, remaining))
    point = [float(b + change * axis) for b, axis in zip(landmarks.crest, root)]
    if not all(math.isfinite(v) for v in point):
        raise ValueError("non_finite_projection")
    return {"crest": point, "displacement_pixels": change * measured["root_length_pixels"],
            "axial_root_fraction": min(1.0, current_fraction + change),
            "apex_level_clamped": requested_fraction > remaining,
            "lateral_offset_preserved": True}


def surface_overlay(surface: OverlaySurface, request: OverlayRequest, config: dict) -> dict:
    identity = {"tooth_id": surface.tooth_id, "surface_id": surface.surface_id}

    def withheld(reason):
        return {**identity, "status": "withheld", "reason": reason}

    if surface.review_status == "unreviewed" or (surface.review_status == "reviewer_confirmed" and not surface.reviewer_id):
        return withheld("reviewer_confirmation_required")
    if surface.landmark_reliability != "acceptable":
        return withheld("unreliable_or_missing_landmarks")
    if surface.landmarks is None or any(getattr(surface.landmarks, name) is None for name in ("cej", "crest", "apex")):
        return withheld("missing_landmarks")
    if surface.rbl_percent is None:
        return withheld("missing_rbl_measurement")
    if surface.root_length is None:
        return withheld("explicit_physical_root_length_required")
    marks = Landmarks(**surface.landmarks.model_dump())
    if any(not (0 <= point[0] <= request.width and 0 <= point[1] <= request.height)
           for point in (marks.cej, marks.crest, marks.apex)):
        return withheld("landmarks_outside_image")
    try:
        measured = projected_measurement(marks)
        if abs(measured["rbl_percent"] - surface.rbl_percent) > 0.05:
            return withheld("baseline_landmark_mismatch")
        treated = crest_projection(marks, surface.rbl_percent, config["treated_annual_mm"],
                                   surface.root_length.value_mm, request.follow_up_months)
        untreated = crest_projection(marks, surface.rbl_percent, config["untreated_annual_mm"],
                                     surface.root_length.value_mm, request.follow_up_months)
    except ValueError as error:
        return withheld(str(error))
    for projection in (treated, untreated):
        x, y = projection["crest"]
        if not (0 <= x <= request.width and 0 <= y <= request.height):
            return withheld("projected_crest_outside_image")
    numerical = predict_progression(surface.rbl_percent, request.follow_up_months,
                                    surface.root_length.value_mm, config["untreated_annual_mm"], config["treated_annual_mm"])
    return {**identity, "status": "projected", "original": marks.model_dump(),
            "current_rbl_percent": numerical["current_rbl"],
            "root_length_pixels": measured["root_length_pixels"],
            "root_length": surface.root_length.model_dump(), "reviewer_id": surface.reviewer_id,
            "measurement_review_status": surface.review_status,
            "treated": {**treated, "rbl_percent": numerical["treated_rbl"]},
            "untreated": {**untreated, "rbl_percent": numerical["untreated_rbl"]},
            "trajectory": [{"time_months": month, "treated_rbl_percent": value["treated_rbl"],
                            "untreated_rbl_percent": value["untreated_rbl"], "difference_percentage_points": value["difference_pp"]}
                           for month in (0, 6, 12, 24, 36, 60)
                           for value in [predict_progression(surface.rbl_percent, month, surface.root_length.value_mm,
                                                            config["untreated_annual_mm"], config["treated_annual_mm"])]]}


@router.post("/overlays")
def overlays(payload: OverlayRequest):
    config = load_config()
    surfaces = [surface_overlay(surface, payload, config) for surface in payload.surfaces]
    projected = sum(s["status"] == "projected" for s in surfaces)
    return {"image_id": payload.image_id, "width": payload.width, "height": payload.height,
            "follow_up_months": payload.follow_up_months, "coordinate_space": "original_image_pixels",
            "surfaces": surfaces, "projected_count": projected, "withheld_count": len(surfaces) - projected,
            "treated_stabilization": config["treated_annual_mm"] == 0,
            "parameters": config, "experimental_only": True, "clinical_validation": False,
            "image_pixels_modified": False,
            "synthetic_approach_review": "Dentist-reviewed, as reported by the research team",
            "individual_measurements_expert_verified": False,
            "projection_method": "Each crest translates along its own CEJ-apex direction; its lateral offset is preserved; axial travel stops at the apex level.",
            "disclaimer": DISCLAIMER}
