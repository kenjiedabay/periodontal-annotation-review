"""Progression is additive to the owner's original clinical inference contract."""
import copy
import io

from fastapi import UploadFile
import numpy as np
from PIL import Image

import main


def test_unified_review_keeps_native_clinical_results_and_passes_predicted_masks(monkeypatch):
    native = {'model_status': 'available', 'detector_status': 'available',
              'instances': [{'instance_id': 1, 'bbox': [5, 5, 55, 60], 'confidence': .97}],
              'tooth_protection_mask_urls': ['predicted-mask-fixture'],
              'overall_rbl': {'status': 'uncertain', 'overall_rbl_percent': 34,
                              'best_guess_category': 'original-native-category'},
              'original_structural_result': {'unchanged': True}}
    anatomy = {'model_status': 'unavailable', 'reason': 'original-optional-model-absent'}
    localized = {'model_status': 'available', 'teeth': [], 'valid_surface_count': 0}
    original = copy.deepcopy(native)
    calls = []
    monkeypatch.setattr(main, 'assert_ai_access', lambda *_: None)
    monkeypatch.setattr(main.connected_perio_service, 'predict', lambda *args: (calls.append('native') or native))
    monkeypatch.setattr(main.anatomy_service, 'predict', lambda *args: anatomy)

    def measure(image_id, image, detection):
        assert detection['instances'] == original['instances']
        assert detection['tooth_protection_mask_urls'] == original['tooth_protection_mask_urls']
        calls.append('localized')
        return copy.deepcopy(localized)

    monkeypatch.setattr(main.localized_rbl_service, 'predict_detected', measure)
    monkeypatch.setattr(main, 'propose_contours', lambda *args: {'proposals': [], 'reason': 'no_complete_neighboring_landmarks'})
    data = io.BytesIO()
    Image.fromarray(np.full((64, 64), 127, dtype=np.uint8)).save(data, format='PNG')
    payload = data.getvalue()
    response = main.unified_model_review('fixture', UploadFile(file=io.BytesIO(payload), filename='fixture.png'))
    assert calls == ['native', 'localized']
    assert native == original
    assert response['connected_perio_kpt'] == original
    assert response['full_image_anatomy'] == anatomy
    assert response['localized_rbl']['model_status'] == 'available'
    assert response['localized_rbl']['contour_review']['reason'] == 'no_complete_neighboring_landmarks'
    assert response['separation']['checkpoints_modified'] is False


def test_unified_review_uses_original_detector_fallback_if_native_landmarks_unavailable(monkeypatch):
    native = {'model_status': 'unavailable', 'detector_status': 'available', 'instances': [],
              'tooth_protection_mask_urls': ['mask'], 'overall_rbl': {'status': 'not_assessable'}}
    original = copy.deepcopy(native)
    detection = {'model_status': 'available', 'instances': [{'instance_id': 1, 'bbox': [1, 1, 63, 63]}],
                 'tooth_protection_mask_urls': ['mask']}
    monkeypatch.setattr(main, 'assert_ai_access', lambda *_: None)
    monkeypatch.setattr(main.connected_perio_service, 'predict', lambda *_: native)
    monkeypatch.setattr(main.tooth_service, 'predict', lambda *_: detection)
    monkeypatch.setattr(main.anatomy_service, 'predict', lambda *_: {'model_status': 'unavailable'})

    def measure(*args):
        assert args[-1] == detection
        return {'model_status': 'available', 'teeth': []}

    monkeypatch.setattr(main.localized_rbl_service, 'predict_detected', measure)
    monkeypatch.setattr(main, 'propose_contours', lambda *_: {'proposals': []})
    stream = io.BytesIO()
    Image.new('L', (64, 64), 127).save(stream, format='PNG')
    response = main.unified_model_review('fixture', UploadFile(file=io.BytesIO(stream.getvalue()), filename='fixture.png'))
    assert response['connected_perio_kpt'] == original
    assert native == original
