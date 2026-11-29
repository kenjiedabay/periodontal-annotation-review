import cv2
import numpy as np
from fastapi.testclient import TestClient

import main
from app.image_intake import classify_dental_image


def _radiograph() -> np.ndarray:
    image = np.zeros((256, 256), np.uint8)
    for x in (55, 100, 145, 190):
        cv2.ellipse(image, (x, 85), (25, 42), 0, 0, 360, 210, -1)
        cv2.line(image, (x, 120), (x, 230), 145, 13)
    return cv2.GaussianBlur(image, (5, 5), 0)


def _intraoral() -> np.ndarray:
    image = np.full((256, 256, 3), (65, 70, 175), np.uint8)
    for x in (55, 105, 155, 205):
        cv2.ellipse(image, (x, 115), (25, 55), 0, 0, 360, (185, 205, 220), -1)
        cv2.ellipse(image, (x, 115), (25, 55), 0, 0, 360, (35, 40, 75), 3)
        cv2.line(image, (x - 18, 110), (x + 18, 110), (125, 135, 175), 2)
    return image


def test_supported_modalities_and_invalid_image():
    assert classify_dental_image(_radiograph()).modality == "periapical"
    assert classify_dental_image(_intraoral()).modality == "intraoral"
    invalid = np.full((256, 256, 3), (220, 170, 35), np.uint8)
    assert not classify_dental_image(invalid).valid


def test_validation_endpoint_rejects_unrelated_image():
    ok, encoded = cv2.imencode(".jpg", np.full((256, 256, 3), (220, 170, 35), np.uint8))
    assert ok
    response = TestClient(main.app).post(
        "/api/image-intake/validate",
        files={"file": ("unrelated.jpg", encoded.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 422
    assert "periapical radiograph or an intraoral photograph" in response.json()["detail"]


def test_plausible_looking_image_requires_dental_model_evidence(monkeypatch):
    class NoTeeth:
        @staticmethod
        def predict(_image_id, _image):
            return {"model_status": "available", "instances": []}

    monkeypatch.setattr(main, "tooth_service", NoTeeth())
    ok, encoded = cv2.imencode(".jpg", _radiograph())
    response = TestClient(main.app).post(
        "/api/image-intake/validate",
        files={"file": ("not-dental.jpg", encoded.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 422


def test_two_stage_intraoral_intake_uses_region_not_combined_confidence(monkeypatch):
    class TwoStageEvidence:
        @staticmethod
        def predict(_image_id, _image):
            return {
                "model_status": "available",
                "confidence_threshold": 0.7,
                "detections": [{
                    "region_confidence": 0.723,
                    "grade_confidence": 0.305,
                    "confidence": 0.220,
                }],
            }

    monkeypatch.setattr(main, "gingivitis_service", TwoStageEvidence())
    ok, encoded = cv2.imencode(".jpg", _intraoral())
    assert ok
    response = TestClient(main.app).post(
        "/api/image-intake/validate",
        files={"file": ("intraoral.jpg", encoded.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["modality"] == "intraoral"
