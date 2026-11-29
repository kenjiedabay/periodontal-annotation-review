import math

import pytest

from app.assessment.module import (
    INVALID,
    NOT_ASSESSABLE,
    NOT_AVAILABLE,
    Record,
    ToothMeasurement,
    assess,
    bone_loss_band,
    criterion_band,
    readiness_gate,
)


def tooth(pct=30.0, status="expert_confirmed", tid="16"):
    return ToothMeasurement(
        tooth_id=tid,
        rbl_percent=pct,
        landmark_review_status=status,
        provenance="rater_1",
    )


def rec(**kw):
    base = dict(
        record_id="r1",
        teeth=[tooth()],
        age_at_acquisition=40.0,
        age_provenance="clinic_record_17",
        age_verified=True,
    )
    base.update(kw)
    return Record(**base)


@pytest.mark.parametrize(
    "pct,age,expected",
    [
        (24.99, 100.0, "A"),
        (25.0, 100.0, "B"),
        (100.0, 100.0, "B"),
        (100.0, 99.99, "C"),
        (0.0, 40.0, "A"),
    ],
)
def test_criterion_boundaries(pct, age, expected):
    assert criterion_band(pct, age) == expected


@pytest.mark.parametrize(
    "pct,age",
    [
        (10, 0),
        (10, -5),
        (-1, 40),
        (101, 40),
        (float("nan"), 40),
        (10, float("nan")),
        (True, 40),
    ],
)
def test_criterion_invalid(pct, age):
    assert criterion_band(pct, age) == INVALID


def test_bone_loss_band_edges():
    assert bone_loss_band(14.99) == "<15%"
    assert bone_loss_band(15.0) == "15-33%"
    assert bone_loss_band(33.0) == "15-33%"
    assert bone_loss_band(33.01) == ">33%"


def test_missing_age_blocks_grade_but_not_structure():
    out = assess(rec(age_at_acquisition=None, age_provenance=NOT_AVAILABLE, age_verified=False))
    assert out["gate"]["age_status"] == NOT_AVAILABLE
    assert "current_structural_condition" in out["gate"]["computable_sections"]
    assert "indirect_grade_criterion" not in out["gate"]["computable_sections"]
    assert out["indirect_grade_criterion"]["status"] == NOT_ASSESSABLE
    assert "verified age" in out["indirect_grade_criterion"]["reason"]


def test_unverified_age_blocks_grade():
    gate = readiness_gate(rec(age_verified=False))
    assert gate["age_status"] == "UNVERIFIED"
    assert "indirect_grade_criterion" not in gate["computable_sections"]


@pytest.mark.parametrize("age", [0.0, -3.0, 0.5, 130.0, float("nan")])
def test_invalid_age_blocks(age):
    assert readiness_gate(rec(age_at_acquisition=age))["age_status"] == INVALID


def test_automatic_landmarks_rejected():
    gate = readiness_gate(rec(teeth=[tooth(status="automatic")]))
    assert gate["landmark_review_status"] == "no_reviewed_landmarks"
    assert gate["computable_sections"] == []


def test_partly_reviewed_uses_only_reviewed_teeth():
    out = assess(
        rec(teeth=[tooth(60.0, "automatic", "11"), tooth(20.0, "expert_edited", "12")])
    )
    condition = out["current_structural_condition"]
    assert condition["worst_tooth"] == "12"
    assert condition["worst_rbl_percent"] == 20.0
    assert condition["teeth_measured"] == 1


def test_no_teeth_not_assessable():
    out = assess(rec(teeth=[]))
    assert out["current_structural_condition"]["status"] == NOT_ASSESSABLE


def test_invalid_rbl_excluded():
    gate = readiness_gate(rec(teeth=[tooth(float("nan")), tooth(150.0)]))
    assert gate["rbl_measurement_status"] == INVALID
    assert gate["computable_sections"] == []


def test_modifiers_never_defaulted():
    gate = readiness_gate(rec())
    assert gate["smoking_status"] == NOT_AVAILABLE
    assert gate["diabetes_hba1c_status"] == NOT_AVAILABLE
    assert gate["periodontitis_diagnosis_status"] == NOT_AVAILABLE


def test_no_diagnosis_no_clinical_grade():
    section = assess(rec())["indirect_grade_criterion"]
    assert section["clinical_grade"] == NOT_ASSESSABLE
    assert "criterion_band" in section
    assert "not a prediction" in section["label"]


def test_worst_tooth_drives_ratio():
    section = assess(
        rec(
            teeth=[tooth(10.0, tid="11"), tooth(45.0, tid="22")],
            age_at_acquisition=60.0,
        )
    )["indirect_grade_criterion"]
    assert section["worst_tooth"] == "22"
    assert math.isclose(section["rbl_over_age"], 0.75)
    assert section["criterion_band"] == "B"


def test_forecast_always_not_available():
    out = assess(rec())
    assert "NOT AVAILABLE" in out["future_progression"]
    assert "NOT AVAILABLE" in out["gate"]["future_progression"]


def test_denpar_like_record_has_zero_assessable_grade():
    record = Record(record_id="denpar_1", teeth=[tooth(35.0)])
    out = assess(record)
    assert out["gate"]["age_status"] == NOT_AVAILABLE
    assert out["indirect_grade_criterion"]["status"] == NOT_ASSESSABLE
    assert out["indirect_grade_criterion"]["reason"] == "verified age at image acquisition unavailable"
