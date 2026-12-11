import base64
import copy
import io
import json

import cv2
import numpy as np

from app.rbl_scenarios.contour_proposals import propose_contours


def test_missing_landmarks_report_the_specific_reason_without_inventing_a_curve():
    image, batch = scene()
    batch['teeth'][0]['surfaces'][0]['landmarks']['apex'] = None
    result = propose_contours(image, batch)
    assert result['reason'] == 'no_complete_neighboring_landmarks'
    assert result['proposals'] == []


def test_extra_protection_masks_require_explicit_root_mask_associations():
    image, batch = scene()
    batch['tooth_protection_mask_urls'].append(batch['tooth_protection_mask_urls'][0])
    assert propose_contours(image, batch)['reason'] == 'tooth_mask_association_unavailable'
    for i, tooth in enumerate(batch['teeth']):
        tooth['tooth_mask_index'] = i
    # All masks still block tooth pixels; explicit association restores tracing.
    assert len(propose_contours(image, batch)['proposals']) == 1


def test_refresh_endpoint_uses_supplied_image_geometry_and_masks_without_model_inference(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.rbl_scenarios.contour_proposals import router
    import app.review_foundation as foundation
    monkeypatch.setattr(foundation, 'assert_ai_access', lambda *_: None)
    image, batch = scene()
    ok, encoded = cv2.imencode('.png', image); assert ok
    app = FastAPI(); app.include_router(router)
    client = TestClient(app)
    before = copy.deepcopy(batch)
    response = client.post('/analysis/rbl-scenarios/contours?image_id=software-test',
        data={'payload': json.dumps(batch)}, files={'file': ('radiograph.png', io.BytesIO(encoded.tobytes()), 'image/png')})
    assert response.status_code == 200, response.text
    assert response.json()['proposals'][0]['review_status'] == 'needs_review'
    assert batch == before
    invalid = client.post('/analysis/rbl-scenarios/contours?image_id=software-test',
        data={'payload': '{}'}, files={'file': ('radiograph.png', encoded.tobytes(), 'image/png')})
    assert invalid.status_code == 422


def scene(flat=False, obstruct=False, upper=False):
    height, width = 160, 160
    yy, xx = np.mgrid[:height, :width]
    boundary = 60 + 7 * np.sin(np.clip((xx - 42) / 48, 0, 1) * np.pi)
    image = np.full((height, width), 100, np.uint8) if flat else np.where(yy >= boundary, 175, 55).astype(np.uint8)
    masks = []
    for x0, x1 in [(20, 40), (92, 115)] + ([(65, 70)] if obstruct else []):
        mask = np.zeros((height, width, 4), np.uint8); mask[:, x0:x1+1] = 255
        if upper: mask = np.flipud(mask).copy()
        ok, data = cv2.imencode('.png', mask); assert ok
        masks.append('data:image/png;base64,' + base64.b64encode(data).decode())
    if upper: image = np.flipud(image).copy()
    teeth = []
    for i, x in enumerate([40, 92]):
        marks = {'cej': [x, 20], 'crest': [x + (2 if not i else -2), 60], 'apex': [x, 140]}
        if upper: marks = {k: [p[0], height-1-p[1]] for k,p in marks.items()}
        teeth.append({'tooth_id': str(i+1), 'surfaces': [{'surface_id': 'site', 'landmarks': marks}]})
    if obstruct: teeth.append({'tooth_id': '3', 'surfaces': []})
    return image, {'teeth': teeth, 'tooth_protection_mask_urls': masks}


def test_supported_curve_is_dense_connected_and_never_auto_confirmed():
    image, batch = scene()
    before = image.copy(); result = propose_contours(image, batch)
    assert len(result['proposals']) == 1, result
    proposal = result['proposals'][0]
    points = np.array(proposal['points'])
    assert len(points) > 30
    assert np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) < 3
    assert np.ptp(points[:, 1]) > 3  # Follows the curved image edge, not a straight landmark join.
    assert proposal['review_status'] == 'needs_review'
    assert result['requires_individual_review'] is False
    assert result['reviewer_verification_optional'] is True
    assert result['experimental_unverified'] is True
    assert proposal['evidence']['method'] == 'mask_normalized_gap_dynamic_path_v3'
    assert proposal['evidence']['subpixel_refinement_accepted']
    assert proposal['evidence']['endpoint_shift_pixels'] == 0
    assert proposal['evidence']['landmark_endpoint_axial_error_pixels'] < 1e-6
    assert np.array_equal(image, before)


def test_flat_image_does_not_get_a_fabricated_boundary():
    image, batch = scene(flat=True)
    result = propose_contours(image, batch)
    assert not result['proposals']
    assert result['rejected_pairs'][0]['reason'] == 'weak_image_edge_evidence'


def test_third_tooth_cannot_be_bridged():
    image, batch = scene(obstruct=True)
    result = propose_contours(image, batch)
    assert not result['proposals']
    assert result['rejected_pairs'][0]['reason'] == 'no_connected_image_supported_path'


def test_upper_root_direction_uses_the_same_image_evidence():
    image, batch = scene(upper=True)
    assert len(propose_contours(image, batch)['proposals']) == 1


def test_gap_search_uses_segmented_width_profile_without_a_fixed_width_strip():
    image, batch = scene()
    result = propose_contours(image, batch)
    evidence = result['proposals'][0]['evidence']
    assert evidence['fixed_width_strip_used'] is False
    assert evidence['dense_vertex_count'] > 30
    assert evidence['search_gap_width_range_pixels'][0] > 40


def test_missing_masks_and_incompatible_roots_are_withheld():
    image, batch = scene(); batch['tooth_protection_mask_urls'].pop()
    assert propose_contours(image, batch)['reason'] == 'complete_tooth_masks_required'
    image, batch = scene(); batch['teeth'][1]['surfaces'][0]['landmarks']['apex'] = [92, 0]
    result = propose_contours(image, batch)
    assert not result['proposals']
    assert result['rejected_pairs'][0]['reason'] == 'incompatible_root_directions'


def test_available_bone_line_overlay_is_a_hint_and_never_bypasses_review():
    image, batch = scene()
    overlay = np.zeros((*image.shape, 4), np.uint8)
    points = np.array([[x, round(60+7*np.sin((x-42)/48*np.pi))] for x in range(42,91)], np.int32)
    cv2.polylines(overlay, [points], False, (32,176,255,235), 3)
    ok, data = cv2.imencode('.png', overlay); assert ok
    result = propose_contours(image, batch, {'model_status':'available', 'bone_overlay_url':'data:image/png;base64,'+base64.b64encode(data).decode()})
    assert len(result['proposals']) == 1
    assert result['proposals'][0]['evidence']['bone_line_hint_used'] is True
    assert result['proposals'][0]['review_status'] == 'needs_review'
