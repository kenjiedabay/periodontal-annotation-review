"""Deterministic projection/API checks; fixtures are not clinical evidence."""
import copy
import json
import math

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.rbl_scenarios.api import Landmarks
from app.rbl_scenarios.overlays import router, crest_projection


@pytest.fixture
def client():
    app = FastAPI(); app.include_router(router)
    return TestClient(app)


@pytest.fixture
def payload():
    return {"image_id": "software-fixture", "width": 400, "height": 400, "follow_up_months": 60,
            "surfaces": [{"tooth_id": "1", "surface_id": "surface-1", "rbl_percent": 25.,
                          "review_status": "automatic_gates_passed", "landmark_reliability": "acceptable",
                          "landmarks": {"cej": [50., 10.], "crest": [55., 35.], "apex": [50., 110.]},
                          "root_length": {"value_mm": 13., "source": "assumed", "reference": "Explicit software assumption; not pixels"}}]}


def test_stabilization_and_localized_root_axis_projection(client, payload):
    r = client.post('/analysis/rbl-scenarios/overlays', json=payload)
    assert r.status_code == 200, r.text
    value = r.json(); s = value['surfaces'][0]
    assert s['treated']['crest'] == [55., 35.]
    expected = 100 * (.57 / 7) * 5 / 13
    assert s['untreated']['crest'] == pytest.approx([55., 35 + expected])
    assert s['untreated']['rbl_percent'] == 28.13
    assert s['measurement_review_status'] == 'automatic_gates_passed'
    assert value['individual_measurements_expert_verified'] is False
    assert value['clinical_validation'] is False
    assert value['image_pixels_modified'] is False
    assert len(s['trajectory']) == 6


@pytest.mark.parametrize('root', [(0, 100), (0, -100), (100, 0), (-60, -80), (60, 80)])
def test_upper_lower_and_rotated_teeth_follow_their_own_directions(root):
    cej = [150., 150.]; apex = [cej[0] + root[0], cej[1] + root[1]]
    crest = [cej[0] + .25 * root[0], cej[1] + .25 * root[1]]
    value = crest_projection(Landmarks(cej=cej, crest=crest, apex=apex), 25, .57 / 7, 13, 60)
    offset = [value['crest'][i] - crest[i] for i in range(2)]
    assert offset == pytest.approx([v * (.57 / 7) * 5 / 13 for v in root])


def test_zero_months_keeps_exact_original_points(client, payload):
    payload['follow_up_months'] = 0
    s = client.post('/analysis/rbl-scenarios/overlays', json=payload).json()['surfaces'][0]
    assert s['treated']['crest'] == s['untreated']['crest'] == payload['surfaces'][0]['landmarks']['crest']
    assert s['untreated']['displacement_pixels'] == 0


@pytest.mark.parametrize('length', [1., 7.99, 25.01, 100.])
def test_unrealistic_illustrative_lengths_cannot_inflate_overlay_progression(client, payload, length):
    payload['surfaces'][0]['root_length']['value_mm'] = length
    response = client.post('/analysis/rbl-scenarios/overlays', json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize('length', [8., 13., 25.])
def test_documented_illustrative_length_bounds_are_inclusive(client, payload, length):
    payload['surfaces'][0]['root_length']['value_mm'] = length
    assert client.post('/analysis/rbl-scenarios/overlays', json=payload).status_code == 200


def test_apex_cap_preserves_lateral_offset_without_axial_extrapolation():
    marks = Landmarks(cej=[50, 10], crest=[55, 109], apex=[50, 110])
    value = crest_projection(marks, 99, 10, .1, 60)
    assert value['crest'] == pytest.approx([55., 110.])
    assert value['axial_root_fraction'] == 1
    assert value['apex_level_clamped'] is True
    assert value['crest'][0] - marks.cej[0] == marks.crest[0] - marks.cej[0]


def test_multiple_surfaces_do_not_share_a_global_line_translation(client, payload):
    second = copy.deepcopy(payload['surfaces'][0]); second.update(tooth_id='2', landmarks={
        'cej': [300., 300.], 'crest': [250., 300.], 'apex': [100., 300.]})
    payload['surfaces'].append(second)
    values = client.post('/analysis/rbl-scenarios/overlays', json=payload).json()['surfaces']
    assert values[0]['untreated']['crest'][0] == 55
    assert values[0]['untreated']['crest'][1] > 35
    assert values[1]['untreated']['crest'][0] < 250
    assert values[1]['untreated']['crest'][1] == 300


@pytest.mark.parametrize('change,reason', [
    ({'review_status': 'unreviewed'}, 'reviewer_confirmation_required'),
    ({'review_status': 'reviewer_confirmed'}, 'reviewer_confirmation_required'),
    ({'landmark_reliability': 'uncertain'}, 'unreliable_or_missing_landmarks'),
    ({'landmarks': {'cej': [50, 10], 'crest': [55, 35]}}, 'missing_landmarks'),
    ({'landmarks': None}, 'missing_landmarks'),
    ({'rbl_percent': None}, 'missing_rbl_measurement'),
    ({'rbl_percent': 30.}, 'baseline_landmark_mismatch'),
    ({'root_length': None}, 'explicit_physical_root_length_required'),
    ({'landmarks': {'cej': [500, 10], 'crest': [500, 35], 'apex': [500, 110]}}, 'landmarks_outside_image'),
])
def test_invalid_surface_is_withheld_without_blocking_other_teeth(client, payload, change, reason):
    rejected = copy.deepcopy(payload['surfaces'][0]); rejected.update(tooth_id='rejected', **change)
    payload['surfaces'].append(rejected)
    r = client.post('/analysis/rbl-scenarios/overlays', json=payload)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['projected_count'] == data['withheld_count'] == 1
    assert data['surfaces'][1] == {'tooth_id': 'rejected', 'surface_id': 'surface-1', 'status': 'withheld', 'reason': reason}


@pytest.mark.parametrize('months', [-1, 61, True, 2.5])
def test_invalid_duration_returns_422(client, payload, months):
    payload['follow_up_months'] = months
    assert client.post('/analysis/rbl-scenarios/overlays', json=payload).status_code == 422


@pytest.mark.parametrize('baseline', [0., 100.])
def test_rbl_boundaries(client, payload, baseline):
    payload['surfaces'][0]['rbl_percent'] = baseline
    payload['surfaces'][0]['landmarks']['crest'] = [55., 10 + baseline]
    r = client.post('/analysis/rbl-scenarios/overlays', json=payload)
    assert r.status_code == 200
    s = r.json()['surfaces'][0]
    assert 0 <= s['untreated']['axial_root_fraction'] <= 1
    assert 0 <= s['untreated']['rbl_percent'] <= 100


def test_pixel_scaling_changes_only_pixel_displacement(client, payload):
    first = client.post('/analysis/rbl-scenarios/overlays', json=payload).json()['surfaces'][0]
    payload['surfaces'][0]['landmarks'] = {k: [2 * x for x in point] for k, point in payload['surfaces'][0]['landmarks'].items()}
    second = client.post('/analysis/rbl-scenarios/overlays', json=payload).json()['surfaces'][0]
    assert second['untreated']['rbl_percent'] == first['untreated']['rbl_percent']
    assert second['untreated']['displacement_pixels'] == pytest.approx(2 * first['untreated']['displacement_pixels'])


def test_duplicate_sites_and_nonfinite_coordinates_are_rejected(client, payload):
    payload['surfaces'].append(copy.deepcopy(payload['surfaces'][0]))
    assert client.post('/analysis/rbl-scenarios/overlays', json=payload).status_code == 422
    payload['surfaces'].pop(); payload['surfaces'][0]['landmarks']['apex'][0] = math.nan
    assert client.post('/analysis/rbl-scenarios/overlays', content=json.dumps(payload), headers={'Content-Type': 'application/json'}).status_code == 422
