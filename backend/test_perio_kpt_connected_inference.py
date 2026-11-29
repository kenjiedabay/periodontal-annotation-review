import pickle

import numpy as np
import pytest
import torch
from app.hybrid_boneline_inference import HybridBoneLineService
from fastapi.testclient import TestClient

from main import app
from app import perio_kpt_connected_inference as connected


class UnsupportedCheckpointMetadata:
    pass


def test_safe_checkpoint_loader_accepts_tensor_state_and_numpy_rng_metadata(tmp_path):
    checkpoint = tmp_path / "legacy-container.pt"
    torch.save({"model_state_dict": {"weight": torch.ones(1)},
                "numpy_rng_state": np.random.get_state()}, checkpoint)
    payload = connected._safe_torch_load(checkpoint)
    assert payload["model_state_dict"]["weight"].item() == 1.0


def test_safe_checkpoint_loader_rejects_unallowlisted_globals_without_fallback(tmp_path):
    checkpoint = tmp_path / "unsupported-container.pt"
    torch.save({"model_state_dict": {"weight": torch.ones(1)},
                "unexpected": UnsupportedCheckpointMetadata()}, checkpoint)
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        connected._safe_torch_load(checkpoint)


def test_batched_root_class_rbl_matches_three_eval_calls():
    torch.manual_seed(42)
    model = connected.PerioRBLRegressor().eval()
    image = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        separate = torch.cat([
            model(image, torch.tensor([class_id])) for class_id in range(3)
        ], dim=0)
        batched = connected._batched_rbl_by_root_class(model, image, torch.device("cpu"))
    torch.testing.assert_close(batched, separate, rtol=1e-5, atol=1e-5)


def test_measurement_withholds_low_confidence():
    points = [(10.0, 10.0)] * 11
    confidence = [0.9] * 11
    confidence[connected.LANDMARK_INDEX["CEJ-m"]] = 0.2
    result = connected.ConnectedPerioService._measurement(points, confidence, "mesial")
    assert result["status"] == "not_assessable"
    assert result["reason"] == "low_landmark_confidence"


def test_inverted_cej_bone_pair_is_withheld_as_invalid_geometry():
    points = [(10.0, 10.0)] * 11
    points[connected.LANDMARK_INDEX["CEJ-m"]] = (10.0, 20.0)
    points[connected.LANDMARK_INDEX["BL-m"]] = (10.0, 5.0)
    points[connected.LANDMARK_INDEX["RL-m"]] = (10.0, 120.0)
    points[connected.LANDMARK_INDEX["RL-c"]] = (10.0, 110.0)
    confidence = [0.9] * 11
    measurements = {"mesial": connected.ConnectedPerioService._measurement(points, confidence, "mesial"),
                    "distal": {"status": "uncertain"}}
    assert measurements["mesial"]["status"] == "not_assessable"
    assert measurements["mesial"]["reason"] == "invalid_geometry"
    records = connected.ConnectedPerioService._landmark_records(points, confidence, measurements)
    by_name = {record["type"]: record for record in records}
    assert by_name["CEJ-m"]["withheld_reason"] == "invalid_or_incomplete_surface_geometry"
    assert by_name["BL-m"]["withheld_reason"] == "invalid_or_incomplete_surface_geometry"
    assert "x" not in by_name["CEJ-m"] and "x" not in by_name["BL-m"]


def test_measurement_reports_root_uncertainty_range():
    points = [(10.0, 10.0)] * 11
    points[connected.LANDMARK_INDEX["CEJ-m"]] = (10.0, 10.0)
    points[connected.LANDMARK_INDEX["BL-m"]] = (10.0, 30.0)
    points[connected.LANDMARK_INDEX["RL-m"]] = (10.0, 110.0)
    points[connected.LANDMARK_INDEX["RL-c"]] = (10.0, 90.0)
    result = connected.ConnectedPerioService._measurement(points, [0.9] * 11, "mesial")
    assert result["status"] == "uncertain"
    assert result["reason"] == "root_class_not_predicted"
    assert result["preliminary_rbl_range_percent"] == [20.0, 25.0]


def test_measurement_keeps_one_valid_root_hypothesis_without_inventing_root_class():
    points = [(10.0, 10.0)] * 11
    points[connected.LANDMARK_INDEX["CEJ-m"]] = (10.0, 10.0)
    points[connected.LANDMARK_INDEX["BL-m"]] = (10.0, 30.0)
    points[connected.LANDMARK_INDEX["RL-m"]] = (10.0, 110.0)
    confidence = [0.9] * 11
    confidence[connected.LANDMARK_INDEX["RL-c"]] = 0.1
    result = connected.ConnectedPerioService._measurement(points, confidence, "mesial")
    assert result["status"] == "uncertain"
    assert result["reason"] == "root_class_not_predicted"
    assert result["preliminary_rbl_range_percent"] == [20.0, 20.0]
    assert result["central_root_percent"] is None


def test_measurement_reports_low_root_confidence_when_both_hypotheses_are_low():
    points = [(10.0, 10.0)] * 11
    points[connected.LANDMARK_INDEX["CEJ-m"]] = (10.0, 10.0)
    points[connected.LANDMARK_INDEX["BL-m"]] = (10.0, 30.0)
    confidence = [0.9] * 11
    confidence[connected.LANDMARK_INDEX["RL-m"]] = 0.1
    confidence[connected.LANDMARK_INDEX["RL-c"]] = 0.1
    result = connected.ConnectedPerioService._measurement(points, confidence, "mesial")
    assert result["status"] == "not_assessable"
    assert result["reason"] == "low_root_landmark_confidence"


def test_landmark_records_omit_withheld_coordinates_and_auxiliary_channels():
    points = [(float(index), float(index + 1)) for index in range(11)]
    measurements = {"mesial": {"status": "uncertain"}, "distal": {"status": "uncertain"}}
    records = connected.ConnectedPerioService._landmark_records(points, [0.9] * 11, measurements)
    by_name = {record["type"]: record for record in records}
    assert by_name["CEJ-m"]["confidence_status"] == "acceptable"
    assert by_name["CEJ-m"]["x"] == 0.0
    assert by_name["RL-c"]["confidence_status"] == "uncertain"
    assert by_name["RL-c"]["withheld_reason"] == "root_class_or_landmark_applicability_unverified"
    assert "x" not in by_name["RL-c"]
    assert "y" not in by_name["FA"]


def test_landmark_records_withhold_surface_pair_when_geometry_is_invalid():
    points = [(float(index), float(index + 1)) for index in range(11)]
    measurements = {"mesial": {"status": "not_assessable", "reason": "invalid_geometry"},
                    "distal": {"status": "uncertain"}}
    records = connected.ConnectedPerioService._landmark_records(points, [0.9] * 11, measurements)
    by_name = {record["type"]: record for record in records}
    assert by_name["CEJ-m"]["withheld_reason"] == "invalid_or_incomplete_surface_geometry"
    assert "x" not in by_name["CEJ-m"]
    assert by_name["CEJ-d"]["confidence_status"] == "acceptable"


def test_low_confidence_surface_uses_one_shared_incomplete_pair_reason():
    points = [(float(index), float(index + 1)) for index in range(11)]
    confidence = [0.9] * 11
    confidence[connected.LANDMARK_INDEX["CEJ-m"]] = 0.1
    measurements = {"mesial": {"status": "not_assessable", "reason": "low_landmark_confidence"},
                    "distal": {"status": "uncertain"}}
    records = connected.ConnectedPerioService._landmark_records(points, confidence, measurements)
    by_name = {record["type"]: record for record in records}
    assert by_name["CEJ-m"]["withheld_reason"] == "surface_pair_incomplete"
    assert by_name["BL-m"]["withheld_reason"] == "surface_pair_incomplete"
    assert by_name["CEJ-d"]["confidence_status"] == "acceptable"


def test_all_low_confidence_landmarks_emit_no_coordinates():
    points = [(float(index), float(index + 1)) for index in range(11)]
    measurements = {"mesial": {"status": "not_assessable", "reason": "low_landmark_confidence"},
                    "distal": {"status": "not_assessable", "reason": "low_landmark_confidence"}}
    records = connected.ConnectedPerioService._landmark_records(points, [0.1] * 11, measurements)
    assert records
    assert all("x" not in record and "y" not in record for record in records)


def test_overall_rbl_is_surface_mean_and_keeps_maximum_separate():
    instances = [
        {"instance_id": 1, "direct_rbl": {
            "mesial": {"status": "uncertain", "rbl_percent": 10.0,
                        "uncertainty_interval_percent": [5.0, 15.0]},
            "distal": {"status": "acceptable", "rbl_percent": 20.0,
                        "uncertainty_interval_percent": [18.0, 22.0]}}},
        {"instance_id": 2, "direct_rbl": {
            "mesial": {"status": "unavailable"},
            "distal": {"status": "uncertain", "rbl_percent": 30.0,
                        "uncertainty_interval_percent": [25.0, 35.0]}}},
    ]
    result = connected.ConnectedPerioService._overall_rbl(instances)
    assert result["overall_rbl_percent"] == 20.0
    assert result["included_surface_count"] == 3
    assert result["possible_surface_count"] == 4
    assert result["highest_surface"] == {"instance_id": 2, "surface": "distal", "rbl_percent": 30.0}
    assert result["status"] == "uncertain"
    assert result["clinical_periodontitis_stage"] is None


def test_overall_rbl_withholds_when_no_surface_is_available():
    result = connected.ConnectedPerioService._overall_rbl(
        [{"instance_id": 1, "direct_rbl": {"mesial": {"status": "unavailable"},
                                              "distal": {"status": "unavailable"}}}])
    assert result["status"] == "not_assessable"
    assert result["overall_rbl_percent"] is None
    assert result["included_surface_count"] == 0
    assert result["possible_surface_count"] == 2


def test_preview_endpoint_contract(monkeypatch):
    expected = {"image_id":"demo", "task":"connected_perio_kpt_research_preview",
                "model_status":"available", "detector_status":"available", "detector_version":"test",
                "landmark_model_version":"test", "width":8, "height":8, "instances":[],
                "disclaimer":"research", "limitations":[]}
    monkeypatch.setattr(connected.service, "predict", lambda image_id, image: {**expected, "image_id": image_id})
    monkeypatch.setattr("main.assert_ai_access", lambda *args: None)
    ok, encoded = connected.cv2.imencode(".png", np.zeros((8, 8), dtype=np.uint8))
    assert ok
    response = TestClient(app).post("/analysis/perio-kpt-preview?image_id=demo",
                                    files={"file": ("demo.png", encoded.tobytes(), "image/png")})
    assert response.status_code == 200
    assert response.json()["task"] == "connected_perio_kpt_research_preview"


def test_hybrid_pipeline_preserves_stage_order_and_does_not_claim_linkage(monkeypatch):
    monkeypatch.setattr("app.hybrid_boneline_inference.denpar_coarse_service.predict",
                        lambda image_id, image: {"model_status": "available", "image_id": image_id})
    monkeypatch.setattr("app.hybrid_boneline_inference.perio_kpt_service.predict",
                        lambda image_id, image: {"model_status": "available", "image_id": image_id,
                                                "instances": [{"measurements": {
                                                    "mesial": {"status": "uncertain"},
                                                    "distal": {"status": "not_assessable"}}}]})
    result = HybridBoneLineService().predict("demo", np.zeros((8, 8), dtype=np.uint8))
    assert result["stage_order"][:3] == ["denpar_full_image_coarse_bone_line",
                                         "denpar_tooth_instance_crop", "perio_kpt_fine_landmarks"]
    assert result["fine_measurement_summary"] == {"tooth_instances": 1, "surface_measurements": 2,
                                                    "assessable": 0, "uncertain": 1, "not_assessable": 1}
    assert result["coarse_to_fine_linkage"]["used_for_measurement"] is False


def test_unified_review_keeps_model_outputs_separate(monkeypatch):
    connected_result = {"model_status":"available", "instances":[]}
    anatomy_result = {"model_status":"available", "points":{"cej":[], "apex":[]}}
    monkeypatch.setattr("main.connected_perio_service.predict", lambda image_id, image: connected_result)
    monkeypatch.setattr("main.anatomy_service.predict", lambda image_id, image: anatomy_result)
    monkeypatch.setattr("main.assert_ai_access", lambda *args: None)
    ok, encoded = connected.cv2.imencode(".png", np.zeros((8, 8), dtype=np.uint8)); assert ok
    response = TestClient(app).post("/analysis/unified-model-review?image_id=demo",
                                    files={"file": ("demo.png", encoded.tobytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["connected_perio_kpt"] == connected_result
    assert body["full_image_anatomy"] == anatomy_result
    assert body["separation"] == {"datasets_merged": False, "checkpoints_modified": False,
                                  "expert_annotations_are_model_outputs": False}
