"""Reviewer-confirmed mathematical scenarios. No learning or patient forecast."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .rbl_progression import predict_progression

class ScenarioRoute(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()

        async def validated(request):
            try:
                return await original(request)
            except RequestValidationError as error:
                # JSON NaN/Infinity are rejected, but echoing those values in
                # FastAPI's default validation response also breaks JSON encoding.
                return JSONResponse(status_code=422, content={"detail": [
                    {key: item[key] for key in ("type", "loc", "msg")}
                    for item in error.errors()]})
        return validated


router = APIRouter(prefix="/analysis/rbl-scenarios", tags=["experimental RBL scenarios"], route_class=ScenarioRoute)
CONFIG_PATH = Path(__file__).with_name("progression_config.json")
TIMEPOINTS = (0, 6, 12, 24, 36, 60)
ASSUMED_ROOT_MIN_MM = 8.0
ASSUMED_ROOT_MAX_MM = 25.0
SOURCE = {
    "title": "Disease progression in periodontally treated and untreated patients - a retrospective study",
    "authors": "Kocher et al.",
    "year": 2000,
    "doi": "10.1034/j.1600-051x.2000.027011866.x",
    "pmid": "11073331",
    "url": "https://onlinelibrary.wiley.com/doi/10.1034/j.1600-051x.2000.027011866.x",
    "verification": "Publisher abstract checked: untreated group mean 0.57 mm over approximately 7 years (n=14).",
    "rate_interpretation": "Dividing the group mean by 7 and extrapolating linearly is an illustrative assumption, not an individual annual rate.",
    "treated_interpretation": "Zero mm/year is an assumed stabilization scenario; it is not an estimated treatment effect. The study reported a small group mean bone gain.",
}
DISCLAIMER = (
    "Experimental mathematical simulation for expert review, not a clinically validated "
    "patient-specific prediction or treatment recommendation. Linear rates and root length "
    "are scenario inputs. Zero treated loss assumes stabilization, not guaranteed benefit."
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Pixel = Annotated[float, Field(ge=0, strict=True)]


class Landmarks(StrictModel):
    cej: tuple[Pixel, Pixel]
    crest: tuple[Pixel, Pixel]
    apex: tuple[Pixel, Pixel]


def projected_measurement(landmarks: Landmarks) -> dict:
    """Original-pixel geometry used by the recovered LocalizedUNetV2."""
    root = [a - c for a, c in zip(landmarks.apex, landmarks.cej)]
    offset = [b - c for b, c in zip(landmarks.crest, landmarks.cej)]
    length = math.hypot(*root)
    if length < 5:
        raise ValueError("Missing or invalid CEJ/apex root geometry")
    axial = sum(a * b for a, b in zip(offset, root)) / length
    lateral = math.hypot(*(b - axial * a / length for a, b in zip(root, offset)))
    ratio = 100 * axial / length
    if not all(math.isfinite(v) for v in (length, axial, lateral, ratio)) or not 0 <= ratio <= 100 or lateral / length > 0.35:
        raise ValueError("Invalid or unresolved CEJ/crest/apex association")
    return {"rbl_percent": ratio, "root_length_pixels": length,
            "bone_loss_pixels": axial, "measurement_method": "projected_distance_ratio"}


class ReviewedBaseline(StrictModel):
    image_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    tooth_id: str = Field(min_length=1, max_length=80)
    surface_id: str = Field(min_length=1, max_length=80)
    rbl_percent: float = Field(ge=0, le=100, strict=True)
    measurement_source: Literal["perio_kpt_direct_rbl", "localized_unet_v2", "reviewed_landmarks_projected"]
    review_status: Literal["reviewer_confirmed"]
    reviewer_id: str = Field(min_length=1, max_length=100, pattern=r"\S")
    landmarks: Landmarks | None = None

    @model_validator(mode="after")
    def check_geometry(self):
        if self.measurement_source != "perio_kpt_direct_rbl":
            if self.landmarks is None:
                raise ValueError("CEJ, crest and apex are required for a localized landmark measurement")
            measured = projected_measurement(self.landmarks)
            if abs(measured["rbl_percent"] - self.rbl_percent) > 0.05:
                raise ValueError("Reviewed RBL does not agree with its landmark geometry")
        return self


class RootLength(StrictModel):
    value_mm: float = Field(gt=0, le=100, strict=True)
    source: Literal["assumed", "calibrated"]
    reference: str = Field(min_length=1, max_length=500, pattern=r"\S")
    confirmed: bool = Field(strict=True)

    @model_validator(mode="after")
    def illustrative_range(self):
        if self.source == "assumed" and not ASSUMED_ROOT_MIN_MM <= self.value_mm <= ASSUMED_ROOT_MAX_MM:
            raise ValueError("Illustrative assumed root length must be between 8 and 25 mm; it is not a patient measurement")
        return self

    @field_validator("confirmed")
    @classmethod
    def must_confirm(cls, value):
        if not value:
            raise ValueError("Explicit confirmation of the physical root length is required")
        return value


class ScenarioRequest(StrictModel):
    baseline: ReviewedBaseline
    root_length: RootLength
    follow_up_months: int = Field(ge=0, le=60, strict=True)


class ScenarioConfig(StrictModel):
    model_type: Literal["literature_based_scenario"]
    version: str
    untreated_annual_mm: float = Field(ge=0, le=10, strict=True)
    treated_annual_mm: float = Field(ge=0, le=10, strict=True)
    assumed_root_length_mm: float = Field(ge=ASSUMED_ROOT_MIN_MM, le=ASSUMED_ROOT_MAX_MM)
    source_pmid: str
    clinical_validation: Literal[False]
    experimental_only: Literal[True]


def load_config() -> dict:
    """Read each request so researcher edits do not need a server restart."""
    try:
        path = Path(os.getenv("RBL_SCENARIO_CONFIG", str(CONFIG_PATH)))
        return ScenarioConfig.model_validate_json(path.read_text(encoding="utf-8")).model_dump()
    except (OSError, ValueError) as error:
        raise HTTPException(503, "Experimental RBL scenario configuration is unavailable or invalid") from error


@router.get("/config")
def configuration():
    return {**load_config(), "source_reference": SOURCE, "disclaimer": DISCLAIMER,
            "assumed_root_length_bounds_mm": {"minimum": ASSUMED_ROOT_MIN_MM, "maximum": ASSUMED_ROOT_MAX_MM,
                "interpretation": "illustrative input guardrails, not universal anatomical limits or measured patient values"},
            "trajectory_months": TIMEPOINTS,
            "root_length_note": "Pixel root length is not millimeters. Confirm an identified assumption or a documented calibrated length."}


@router.post("")
def scenarios(payload: ScenarioRequest):
    config = load_config()

    def point(month):
        value = predict_progression(payload.baseline.rbl_percent, month,
                                    payload.root_length.value_mm,
                                    config["untreated_annual_mm"], config["treated_annual_mm"])
        return {"time_months": month, "treated_rbl_percent": value["treated_rbl"],
                "untreated_rbl_percent": value["untreated_rbl"],
                "difference_percentage_points": value["difference_pp"]}

    selected = point(payload.follow_up_months)
    return {
        "status": "EXPERIMENTAL_SCENARIO", "computation": "mathematical_linear_scenario",
        "current_rbl_percent": round(payload.baseline.rbl_percent, 2),
        "follow_up_months": payload.follow_up_months,
        **{k: v for k, v in selected.items() if k != "time_months"},
        "trajectory": [point(month) for month in TIMEPOINTS],
        "baseline": payload.baseline.model_dump(),
        "review_confirmation": "Reviewer declaration for simulation; not credential verification or clinical validation.",
        "root_length": payload.root_length.model_dump(),
        "parameters": config, "source_reference": SOURCE,
        "experimental_only": True, "clinical_validation": False,
        "units": {"rbl": "percent of root length", "difference": "percentage points",
                  "rate": "mm/year", "follow_up": "months", "root_length": "mm"},
        "disclaimer": DISCLAIMER,
    }
