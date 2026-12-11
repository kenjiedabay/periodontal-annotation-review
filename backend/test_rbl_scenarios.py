"""Software and formula checks only; fixtures are not clinical validation."""
import copy
import csv
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from app.rbl_scenarios import api


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app)


@pytest.fixture
def payload():
    return {
        "baseline": {"image_id": "fixture-radiograph", "tooth_id": "1", "surface_id": "mesial",
                     "rbl_percent": 25.0, "measurement_source": "perio_kpt_direct_rbl",
                     "review_status": "reviewer_confirmed", "reviewer_id": "synthetic-test-reviewer"},
        "root_length": {"value_mm": 13.0, "source": "assumed",
                        "reference": "Illustrative assumption, not pixels", "confirmed": True},
        "follow_up_months": 60,
    }


def test_matches_all_supplied_exported_rows(client, payload):
    path = Path(__file__).resolve().parents[1] / "artifacts/rbl-progression-integration-v1/exported/progression_results.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    for row in rows:
        payload["follow_up_months"] = int(row["months"])
        response = client.post("/analysis/rbl-scenarios", json=payload)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["treated_rbl_percent"] == float(row["treated_rbl"])
        assert result["untreated_rbl_percent"] == float(row["untreated_rbl"])
        assert result["difference_percentage_points"] == float(row["difference_pp"])
        assert [p["time_months"] for p in result["trajectory"]] == [0, 6, 12, 24, 36, 60]
        assert result["clinical_validation"] is False
        assert result["computation"] == "mathematical_linear_scenario"


@pytest.mark.parametrize("value", [0.0, 100.0])
def test_boundaries_and_zero_month_are_unchanged(client, payload, value):
    payload["baseline"]["rbl_percent"] = value
    payload["follow_up_months"] = 0
    result = client.post("/analysis/rbl-scenarios", json=payload).json()
    assert result["current_rbl_percent"] == result["treated_rbl_percent"] == result["untreated_rbl_percent"] == value
    assert result["difference_percentage_points"] == 0


def test_saturation_at_100_percent(client, payload):
    payload["baseline"]["rbl_percent"] = 99.99
    result = client.post("/analysis/rbl-scenarios", json=payload).json()
    assert result["untreated_rbl_percent"] == 100
    assert result["treated_rbl_percent"] == 99.99
    assert result["difference_percentage_points"] == .01
    assert all(0 <= p["untreated_rbl_percent"] <= 100 for p in result["trajectory"])


@pytest.mark.parametrize("field,value", [
    ("rbl_percent", -0.1), ("rbl_percent", 100.1), ("rbl_percent", None),
    ("rbl_percent", True), ("rbl_percent", "25"),
    ("review_status", "automatic"), ("review_status", None),
    ("reviewer_id", " "), ("measurement_source", "unreviewed_model"),
])
def test_invalid_or_unreviewed_baseline_is_rejected(client, payload, field, value):
    payload["baseline"][field] = value
    assert client.post("/analysis/rbl-scenarios", json=payload).status_code == 422


@pytest.mark.parametrize("value", [-1, 61, True, 6.5, "12", None])
def test_invalid_duration(client, payload, value):
    payload["follow_up_months"] = value
    assert client.post("/analysis/rbl-scenarios", json=payload).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("value_mm", 0), ("value_mm", -1), ("value_mm", 1), ("value_mm", 7.9), ("value_mm", 25.1), ("value_mm", 101), ("value_mm", True),
    ("value_mm", "13"), ("source", "pixels"), ("source", None),
    ("reference", " "), ("confirmed", False), ("confirmed", 1),
])
def test_explicit_physical_length_and_confirmation_required(client, payload, field, value):
    payload["root_length"][field] = value
    assert client.post("/analysis/rbl-scenarios", json=payload).status_code == 422


def test_missing_baseline_or_length_has_no_default(client, payload):
    for field in ("baseline", "root_length"):
        bad = copy.deepcopy(payload)
        bad.pop(field)
        assert client.post("/analysis/rbl-scenarios", json=bad).status_code == 422


@pytest.mark.parametrize("source", ["localized_unet_v2", "reviewed_landmarks_projected"])
@pytest.mark.parametrize("landmarks", [None, {}, {"cej": [50, 10], "crest": None, "apex": [50, 90]}])
def test_missing_landmarks_are_not_a_zero_baseline(client, payload, landmarks, source):
    payload["baseline"].update(measurement_source=source, landmarks=landmarks)
    assert client.post("/analysis/rbl-scenarios", json=payload).status_code == 422


def test_pixel_geometry_never_becomes_mm(client, payload):
    payload["baseline"].update(measurement_source="localized_unet_v2",
        landmarks={"cej": [50, 10], "crest": [50, 30], "apex": [50, 90]})
    first = client.post("/analysis/rbl-scenarios", json=payload)
    assert first.status_code == 200, first.text
    # A pixel-size change cannot alter the assumed 13 mm scenario denominator.
    payload["baseline"]["landmarks"] = {k: [2 * v for v in xy] for k, xy in payload["baseline"]["landmarks"].items()}
    second = client.post("/analysis/rbl-scenarios", json=payload).json()
    assert second["untreated_rbl_percent"] == first.json()["untreated_rbl_percent"] == 28.13
    payload["root_length"].update(value_mm=26.0, source="calibrated", reference="Synthetic calibration fixture only")
    third = client.post("/analysis/rbl-scenarios", json=payload).json()
    assert third["untreated_rbl_percent"] == 26.57


def test_invalid_or_mismatched_geometry_is_rejected(client, payload):
    payload["baseline"].update(measurement_source="localized_unet_v2",
        landmarks={"cej": [50, 10], "crest": [50, 30], "apex": [50, 10]})
    assert client.post("/analysis/rbl-scenarios", json=payload).status_code == 422
    payload["baseline"]["landmarks"]["apex"] = [50, 170]
    assert client.post("/analysis/rbl-scenarios", json=payload).status_code == 422


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_inputs_rejected_by_schema(payload, value):
    payload["baseline"]["rbl_percent"] = value
    with pytest.raises(ValidationError):
        api.ScenarioRequest.model_validate(payload)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_raw_nonfinite_json_gets_422_instead_of_server_error(client, payload, value):
    payload["baseline"]["rbl_percent"] = value
    response = client.post("/analysis/rbl-scenarios", content=json.dumps(payload),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_configuration_is_configurable_but_cannot_claim_clinical_validation(client, payload, tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    config = json.loads(api.CONFIG_PATH.read_text())
    config["untreated_annual_mm"] = .13
    path.write_text(json.dumps(config))
    monkeypatch.setenv("RBL_SCENARIO_CONFIG", str(path))
    result = client.post("/analysis/rbl-scenarios", json=payload).json()
    assert result["untreated_rbl_percent"] == 30
    config["clinical_validation"] = True
    path.write_text(json.dumps(config))
    assert client.post("/analysis/rbl-scenarios", json=payload).status_code == 503


def test_configuration_documents_units_and_source(client):
    config = client.get("/analysis/rbl-scenarios/config").json()
    assert config["untreated_annual_mm"] == pytest.approx(.57 / 7)
    assert config["treated_annual_mm"] == 0
    assert "group mean" in config["source_reference"]["verification"]
    assert "Pixel" in config["root_length_note"]
