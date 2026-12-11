"""Inference adapter tests with synthetic heatmaps; no training or clinical claims."""
import json
import io

import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import pytest
import torch

from app.localized_rbl import LocalizedRblService, FROZEN_CONFIG, associate
from app import localized_rbl, review_foundation


class HeatmapModel:
    def __init__(self, missing=False):
        self.missing = missing

    def __call__(self, _tensor):
        values = torch.full((1, 3, 256, 256), -10.)
        values[0, 0, 40, 128] = 10
        if not self.missing:
            values[0, 1, 232, 128] = 10
        values[0, 2, 104, 128] = 10
        return values


def service(missing=False):
    value = LocalizedRblService()
    value.load = lambda: None
    value.config = json.loads(FROZEN_CONFIG.read_text())
    value.model = HeatmapModel(missing)
    value.device = torch.device("cpu")
    return value


def test_non_square_crop_restores_original_pixel_coordinates():
    result = service().predict(Image.new("L", (150, 200), 120), [20, 10, 100, 170])
    surface = result["surfaces"][0]
    assert surface["landmarks"] == {"cej": [60., 35.], "crest": [60., 75.], "apex": [60., 155.]}
    assert surface["root_length_pixels"] == 120
    assert surface["rbl_percent"] == pytest.approx(100 / 3)
    assert result["root_length_unit"] == "pixels"


def test_missing_apex_returns_not_assessable_without_substituting_zero():
    result = service(missing=True).predict(Image.new("L", (150, 200), 120), [20, 10, 100, 170])
    assert result["status"] == "not_assessable"
    assert result["surfaces"] == []
    assert result["landmark_counts"]["Apex"] == 0


@pytest.mark.parametrize("box", [[-1, 0, 100, 100], [0, 0, 999, 999], [0, 0, 0, 100], [0, 0, 10, 10], [True, 0, 100, 100]])
def test_invalid_crop_rejected(box):
    with pytest.raises(ValueError):
        service().predict(Image.new("L", (150, 200)), box)


def test_unassociated_crest_withholds_measurement():
    marks = {"CEJ": [{"point": np.array([20., 20.]), "confidence": .9}],
             "Apex": [{"point": np.array([20., 220.]), "confidence": .9}],
             "Crest": [{"point": np.array([200., 80.]), "confidence": .9}]}
    config = json.loads(FROZEN_CONFIG.read_text())["association"]
    assert associate(marks, config) == []


def test_automatic_crops_use_notebook_padding_and_preserve_other_valid_teeth(monkeypatch):
    monkeypatch.setattr(localized_rbl, 'available', lambda: True)
    value = service(); seen = []
    def predict(image, box):
        seen.append(box)
        return {'status': 'measured', 'surfaces': [{'surface_id': 'surface-1', 'rbl_percent': 25.}],
                'crop_box': box, 'reason': None}
    value.predict = predict
    result = value.predict_detected('fixture', Image.new('L', (150, 200)),
        {'model_status': 'available', 'instances': [{'instance_id': 1, 'bbox': [20, 40, 100, 180], 'confidence': .95, 'mask_url': 'data:image/png;base64,fixture'}]})
    assert seen == [[0, 26, 120, 194]]
    assert result['processed_crop_count'] == result['measured_tooth_count'] == result['valid_surface_count'] == 1
    assert result['teeth'][0]['surfaces'][0]['review_status'] == 'automatic_gates_passed'
    assert result['individual_measurements_expert_verified'] is False
    assert result['tooth_protection_mask_urls'] == ['data:image/png;base64,fixture']


def test_measurement_endpoint_preserves_blind_gate_and_validates_uploads(monkeypatch):
    app = FastAPI(); app.include_router(localized_rbl.router)
    client = TestClient(app)
    monkeypatch.setattr(localized_rbl, "service", service())
    monkeypatch.setattr(review_foundation, "assert_ai_access", lambda *args: None)
    stream = io.BytesIO(); Image.new("L", (150, 200), 120).save(stream, format="PNG")
    url = "/analysis/localized-rbl/measure?image_id=synthetic-test"
    files = {"file": ("fixture.png", stream.getvalue(), "image/png")}
    response = client.post(url, files=files, data={"crop_box": "[20,10,100,170]"})
    assert response.status_code == 200, response.text
    assert response.json()["surfaces"][0]["rbl_percent"] == pytest.approx(100 / 3)
    assert client.post(url, files=files, data={"crop_box": "[0,0,0,1]"}).status_code == 422
    assert client.post(url, files={"file": ("invalid.png", b"invalid", "image/png")},
                       data={"crop_box": "[20,10,100,170]"}).status_code == 422

    def deny(*args):
        raise HTTPException(403, "Independent review required")
    monkeypatch.setattr(review_foundation, "assert_ai_access", deny)
    assert client.post(url, files=files, data={"crop_box": "[20,10,100,170]"}).status_code == 403
