"""Assessment-support module for evidence-gated periodontal measurements.

This is not a diagnosis, stage, grade, prognosis, or progression prediction.
It is a research prototype. Future progression is unavailable because these
datasets do not provide a verified longitudinal outcome reference.

Threshold sources:
* RBL/age criterion bands: AAP/EFP 2018 periodontitis grading framework,
  https://www.perio.org/wp-content/uploads/2019/08/Staging-and-Grading-Periodontitis.pdf
* Descriptive radiographic bone-loss bands: 2018 staging framework summarized
  in the AAP staging and grading guide,
  https://www.perio.org/wp-content/uploads/2019/08/Three-Steps-to-Staging-and-Grading-a-Patient.pdf

Neither threshold set is used here to assign a patient diagnosis, stage, or
clinical grade.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

NOT_AVAILABLE = "NOT_AVAILABLE"
NOT_ASSESSABLE = "NOT_ASSESSABLE"
INVALID = "INVALID"

DISCLAIMER = (
    "Research prototype. Not a diagnosis, stage, grade, prognosis or prediction of future progression. "
    "Requires review by a licensed dental professional."
)
GRADE_LABEL = (
    "RBL/age criterion band corresponding to indirect grading evidence; "
    "not a prediction of future deterioration"
)
FORECAST_STATUS = "NOT AVAILABLE - no longitudinal outcome reference"

BONE_LOSS_BAND_EDGES = (15.0, 33.0)  # percent; <15 | 15-33 inclusive | >33
CRITERION_EDGES = (0.25, 1.0)  # <0.25 -> A | 0.25-1.0 inclusive -> B | >1.0 -> C
AGE_RANGE = (1.0, 120.0)
MAX_REASONABLE_PCT = 100.0

REVIEWED_STATUSES = {"expert_confirmed", "expert_edited"}


@dataclass
class ToothMeasurement:
    tooth_id: str  # e.g. an FDI code, or an index when FDI is unknown
    rbl_percent: Optional[float]  # bone loss as % of root length at the worst site of this tooth
    landmark_review_status: str = NOT_AVAILABLE  # expert_confirmed | expert_edited | automatic | NOT_AVAILABLE
    provenance: str = NOT_AVAILABLE  # free text: who/what produced the landmarks


@dataclass
class Record:
    record_id: str
    teeth: list = field(default_factory=list)
    age_at_acquisition: Optional[float] = None
    age_provenance: str = NOT_AVAILABLE  # must name a verified source for age to count
    age_verified: bool = False
    periodontitis_diagnosis: str = NOT_AVAILABLE  # "verified" | NOT_AVAILABLE
    smoking_status: str = NOT_AVAILABLE
    diabetes_hba1c_status: str = NOT_AVAILABLE


def bone_loss_band(pct: float) -> str:
    """Return a descriptive radiographic bone-loss band, not a periodontitis stage."""
    lo, hi = BONE_LOSS_BAND_EDGES
    return "<15%" if pct < lo else "15-33%" if pct <= hi else ">33%"


def criterion_band(rbl_percent: float, age: float) -> str:
    """Return an RBL/age criterion band or ``INVALID`` for impossible inputs.

    Boundaries are <0.25 -> A, 0.25 through 1.0 inclusive -> B, and
    >1.0 -> C. The returned letter is a criterion band, not a patient grade.
    """
    if (
        not _finite(rbl_percent)
        or not _finite(age)
        or age <= 0
        or rbl_percent < 0
        or rbl_percent > MAX_REASONABLE_PCT
    ):
        return INVALID
    ratio = rbl_percent / age
    lo, hi = CRITERION_EDGES
    return "A" if ratio < lo else "B" if ratio <= hi else "C"


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def readiness_gate(r: Record) -> dict:
    """Report each prerequisite independently and list computable sections."""
    out = {"record_id": r.record_id, "blocking_reasons": []}
    block = out["blocking_reasons"]

    if r.age_at_acquisition is None:
        out["age_status"] = NOT_AVAILABLE
        block.append("age at image acquisition not available")
    elif not _finite(r.age_at_acquisition) or not (AGE_RANGE[0] <= r.age_at_acquisition <= AGE_RANGE[1]):
        out["age_status"] = INVALID
        block.append("age outside plausible range or not numeric")
    elif not r.age_verified or r.age_provenance in ("", NOT_AVAILABLE):
        out["age_status"] = "UNVERIFIED"
        block.append("age present but not verified against this record's acquisition")
    else:
        out["age_status"] = "verified"
    out["age_at_acquisition"] = r.age_at_acquisition
    out["age_provenance"] = r.age_provenance

    teeth = r.teeth
    reviewed = [t for t in teeth if t.landmark_review_status in REVIEWED_STATUSES]
    if not teeth:
        out["landmark_review_status"] = NOT_AVAILABLE
        block.append("no tooth measurements supplied")
    elif not reviewed:
        out["landmark_review_status"] = "no_reviewed_landmarks"
        block.append("landmarks not expert-confirmed or expert-edited (automatic landmarks are not accepted)")
    else:
        out["landmark_review_status"] = "all_reviewed" if len(reviewed) == len(teeth) else "partly_reviewed"

    valid = [t for t in reviewed if _finite(t.rbl_percent) and 0 <= t.rbl_percent <= MAX_REASONABLE_PCT]
    out["rbl_measurement_status"] = "available" if valid else (NOT_AVAILABLE if not reviewed else INVALID)
    if reviewed and not valid:
        block.append("reviewed teeth have no valid RBL value")
    out["tooth_site_status"] = (
        "identified"
        if valid and all(t.tooth_id not in ("", None, NOT_AVAILABLE) for t in valid)
        else NOT_AVAILABLE
    )
    out["n_teeth_supplied"] = len(teeth)
    out["n_teeth_reviewed"] = len(reviewed)
    out["n_teeth_with_valid_rbl"] = len(valid)

    out["periodontitis_diagnosis_status"] = (
        "verified" if r.periodontitis_diagnosis == "verified" else NOT_AVAILABLE
    )
    out["smoking_status"] = r.smoking_status
    out["diabetes_hba1c_status"] = r.diabetes_hba1c_status

    sections = []
    if valid and out["tooth_site_status"] == "identified":
        sections.append("current_structural_condition")
    if "current_structural_condition" in sections and out["age_status"] == "verified":
        sections.append("indirect_grade_criterion")
    out["computable_sections"] = sections
    out["future_progression"] = FORECAST_STATUS
    return out


def assess(r: Record) -> dict:
    """Assess the sections permitted by the record-level readiness gate."""
    gate = readiness_gate(r)
    result = {"gate": gate, "disclaimer": DISCLAIMER, "future_progression": FORECAST_STATUS}
    valid = [
        t
        for t in r.teeth
        if t.landmark_review_status in REVIEWED_STATUSES
        and _finite(t.rbl_percent)
        and 0 <= t.rbl_percent <= MAX_REASONABLE_PCT
    ]

    if "current_structural_condition" in gate["computable_sections"]:
        worst = max(valid, key=lambda t: t.rbl_percent)
        result["current_structural_condition"] = {
            "worst_tooth": worst.tooth_id,
            "worst_rbl_percent": worst.rbl_percent,
            "radiographic_bone_loss_band": bone_loss_band(worst.rbl_percent),
            "band_note": "descriptive grouping of radiographic bone loss; not a periodontitis stage",
            "teeth_measured": len(valid),
            "teeth_supplied": len(r.teeth),
            "measurement_provenance": sorted({t.provenance for t in valid}),
            "error_caveat": (
                "Reviewed landmarks only. Measurement agreement with annotation-derived geometry in this project "
                "was about 6 points MAE with annotated landmarks; this is not clinical accuracy."
            ),
        }
    else:
        result["current_structural_condition"] = {
            "status": NOT_ASSESSABLE,
            "reasons": gate["blocking_reasons"],
        }

    if "indirect_grade_criterion" in gate["computable_sections"]:
        worst = max(valid, key=lambda t: t.rbl_percent)
        ratio = worst.rbl_percent / r.age_at_acquisition
        sec = {
            "rbl_over_age": ratio,
            "criterion_band": criterion_band(worst.rbl_percent, r.age_at_acquisition),
            "label": GRADE_LABEL,
            "worst_tooth": worst.tooth_id,
        }
        if gate["periodontitis_diagnosis_status"] != "verified":
            sec["clinical_grade"] = NOT_ASSESSABLE
            sec["clinical_grade_reason"] = (
                "no verified periodontitis diagnosis; ratio shown as research geometry only"
            )
        else:
            sec["clinical_grade"] = NOT_ASSESSABLE
            sec["clinical_grade_reason"] = (
                "grade assignment requires clinician review including smoking and diabetes/HbA1c modifiers"
            )
        sec["modifiers"] = {
            "smoking": r.smoking_status,
            "diabetes_hba1c": r.diabetes_hba1c_status,
            "note": "Modifiers are not applied by this module; NOT_AVAILABLE values are never defaulted.",
        }
        result["indirect_grade_criterion"] = sec
    else:
        reasons = list(gate["blocking_reasons"])
        if "current_structural_condition" not in gate["computable_sections"]:
            reasons.append("reviewed structural measurement required first")
        result["indirect_grade_criterion"] = {
            "status": NOT_ASSESSABLE,
            "reason": (
                "verified age at image acquisition unavailable"
                if gate["age_status"] != "verified"
                else "; ".join(reasons)
            ),
            "reasons": reasons,
        }
    return result
