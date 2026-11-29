"""Synthetic fixtures only. These results are not thesis validation results."""
import io
import json
import math
import zipfile

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import expert_validation as api, expert_validation_store as store
from app import expert_validation_metrics as metrics
from app.expert_validation_schema import Assessment, Landmark, Tooth

PREFIX = '/api/expert-validation'


def auth(code):
    return {'Authorization': 'Bearer fixture-' + code}


def pixels(seed=1):
    return cv2.imencode('.png', np.random.default_rng(seed).integers(0, 255, (40, 50), dtype=np.uint8))[1].tobytes()


def mark(x=None, y=None):
    return {'state': 'visible', 'point': [x, y], 'reason': ''} if x is not None else {'state': 'uncertain', 'point': None, 'reason': 'Synthetic occlusion fixture'}


def assessment(finding='present'):
    return {'quality': 'suitable', 'assessability': 'assessable', 'uncertainty_reasons': [], 'comments': 'Synthetic test only', 'cej_rule_confirmed': True,
            'teeth': [{'tooth_key': 'tooth-11', 'fdi': '11', 'tooth_type': 'molar', 'root_information': 'Synthetic two-root example',
                       'roots': [{'root_id': 'root-m', 'apex': mark(10, 30)}, {'root_id': 'root-d', 'apex': mark(20, 30)}],
                       'surfaces': [{'surface': side, 'finding': finding if side == 'mesial' else 'absent', 'pattern': 'horizontal', 'severity': 'uncertain',
                                     'cej': mark(x, 5), 'crest': mark(x, 10), 'root_id': root, 'uncertainty_reasons': ['Synthetic fixture'], 'notes': ''}
                                    for side, x, root in [('mesial', 10, 'root-m'), ('distal', 20, 'root-d')]],
                       'mask_polygon': [[5, 2], [25, 2], [25, 35], [5, 35]]}]}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'ROOT', tmp_path / 'studies')
    monkeypatch.setattr(store, 'CREDENTIALS', tmp_path / 'credentials.json')
    accounts = [
        {'code': code, 'display_name': 'Dr. Synthetic ' + code, 'roles': roles, 'qualified': code != 'operator', 'qualification': '', 'token_sha256': store.digest(('fixture-' + code).encode())}
        for code, roles in [('operator', ['researcher']), ('expert-a', ['reviewer']), ('expert-b', ['reviewer']), ('panel', ['adjudicator']), ('outsider', ['reviewer'])]]
    accounts.append({'code': 'remote-quiz', 'display_name': 'Dr. Synthetic Remote Quiz', 'roles': ['reviewer'],
                     'qualified': True, 'qualification': '', 'expert_quiz': True,
                     'token_sha256': store.digest(b'fixture-remote-quiz')})
    store.CREDENTIALS.write_text(json.dumps({'accounts': accounts}), encoding='utf-8')
    checkpoint = tmp_path / 'fixture.pt'; checkpoint.write_bytes(b'not a real model - synthetic test')
    monkeypatch.setattr(api, 'checkpoints', lambda model: {'maskrcnn': checkpoint})
    monkeypatch.setattr(store, 'exposure_index', lambda: {'hashes': set(), 'scanned': 1, 'unreadable': 0, 'scope': 'synthetic fixture', 'complete': True})
    def predict(self, image_id, image):
        mask = np.zeros((40, 50), dtype=np.uint8); mask[2:36, 5:26] = 1
        return {'image_id': image_id, 'model_status': 'available', 'model_version': 'synthetic-test-only', 'instances': [
            {'instance_id': 1, 'bbox': [5, 2, 26, 36], 'confidence': .99, 'mask_url': api.tooth.mask_png(mask)}], 'ground_truth': {'forbidden': True}}
    monkeypatch.setattr(api.tooth.ToothSegmentationService, 'predict', predict)
    app = FastAPI(); app.include_router(api.router)
    with TestClient(app) as result:
        yield result


def study(client, purpose='development', reviewers=None):
    response = client.post(PREFIX + '/studies', headers=auth('operator'), json={
        'title': 'Synthetic test study', 'purpose': purpose, 'reviewers': reviewers or ['expert-a', 'expert-b'], 'adjudicators': ['panel'],
        'protocol': {'version': 'test-1', 'instructions': 'Synthetic unit test protocol only; no clinical meaning.', 'approved_by': 'expert-a',
                     'approval_reference': 'fixture-only', 'reference_reviewer': 'expert-a'}})
    assert response.status_code == 201, response.text
    return response.json()['study_id']


def add_case(client, sid, seed=1, **updates):
    metadata = {'dataset_code': 'synthetic', 'source_image_code': f'image-{seed}', 'split': 'development', 'patient_group': None,
                'privacy_checked': True, 'never_used_for_development': False, 'provenance_reference': 'synthetic-fixture', 'eligibility': 'eligible', 'exclusion_reason': ''}
    metadata.update(updates)
    return client.post(f'{PREFIX}/studies/{sid}/cases', headers=auth('operator'), data={'metadata': json.dumps(metadata)}, files={'image': ('private-name-must-not-be-stored.png', pixels(seed), 'image/png')})


def case(client, sid, **updates):
    response = add_case(client, sid, **updates)
    assert response.status_code == 201, response.text
    return response.json()['case_id']


def submit(client, sid, cid, who='expert-a', **updates):
    body = {'parent_id': None, 'decision': 'submitted', 'assessment': assessment()}; body.update(updates)
    return client.post(f'{PREFIX}/studies/{sid}/cases/{cid}/reviews', headers=auth(who), json=body)


def complete(client, sid, cid):
    for who in ('expert-a', 'expert-b'):
        r = submit(client, sid, cid, who); assert r.status_code == 201, r.text


def test_authentication_and_role_boundaries(client):
    assert client.get(PREFIX + '/studies').status_code == 401
    assert client.get(PREFIX + '/studies', headers=auth('invalid')).status_code == 401
    sid = study(client)
    assert client.get(f'{PREFIX}/studies/{sid}/cases', headers=auth('outsider')).status_code == 403
    assert client.get(PREFIX + '/accounts', headers=auth('expert-a')).status_code == 403
    assert client.get(f'{PREFIX}/studies/{sid}/report', headers=auth('expert-a')).status_code == 403


def test_blinding_and_multiple_reviewers(client):
    sid = study(client); cid = case(client, sid); base = f'{PREFIX}/studies/{sid}/cases/{cid}'
    draft = submit(client, sid, cid, decision='draft').json()
    assert client.get(base + '/comparison', headers=auth('expert-a')).status_code == 403
    assert client.post(base + '/predictions', headers=auth('operator')).status_code == 403
    assert submit(client, sid, cid, parent_id=draft['record_id']).status_code == 201
    hidden = client.get(f'{PREFIX}/studies/{sid}/cases', headers=auth('expert-b')).json()[0]
    assert hidden['own_latest'] is None and hidden['own_history'] == []
    assert 'prediction' not in json.dumps(hidden) and 'assessment' not in json.dumps(hidden)
    assert client.get(base + '/comparison', headers=auth('expert-a')).status_code == 403
    assert client.get(f'{PREFIX}/studies/{sid}/export', headers=auth('operator')).status_code == 403
    assert submit(client, sid, cid, 'expert-b').status_code == 201
    assert len(client.get(base + '/comparison', headers=auth('expert-a')).json()['reviews']) == 2


def test_versions_stale_write_and_post_release_lock(client):
    sid = study(client); cid = case(client, sid)
    first = submit(client, sid, cid).json()
    assert submit(client, sid, cid).status_code == 409
    assert submit(client, sid, cid, parent_id=first['record_id']).status_code == 422
    second = submit(client, sid, cid, parent_id=first['record_id'], revision_reason='Corrected typo').json()
    assert first['record_id'] != second['record_id'] and second['version'] == 2
    assert store.events(sid, 'review', cid)[0] == first
    submit(client, sid, cid, 'expert-b')
    client.get(f'{PREFIX}/studies/{sid}/cases/{cid}/comparison', headers=auth('expert-a'))
    assert submit(client, sid, cid, parent_id=second['record_id'], revision_reason='After release').status_code == 409


def test_uncertain_labels_and_separate_surfaces_roots(client):
    sid = study(client); cid = case(client, sid)
    value = assessment('uncertain'); value['teeth'][0]['surfaces'][0]['cej'] = mark()
    response = submit(client, sid, cid, assessment=value)
    assert response.status_code == 201, response.text
    tooth = response.json()['assessment']['teeth'][0]
    assert tooth['surfaces'][0]['finding'] == 'uncertain'
    assert tooth['surfaces'][1]['finding'] == 'absent'
    assert tooth['surfaces'][0]['cej']['point'] is None
    assert {s['root_id'] for s in tooth['surfaces']} == {'root-m', 'root-d'}


@pytest.mark.parametrize('state', ['uncertain', 'not_visible', 'not_applicable'])
def test_invisible_landmark_cannot_have_coordinates(state):
    with pytest.raises(ValidationError):
        Landmark(state=state, point=(1, 2), reason='fixture')


def test_bounds_and_root_links(client):
    sid = study(client); cid = case(client, sid)
    value = assessment(); value['teeth'][0]['surfaces'][0]['cej']['point'] = [500, 100]
    assert submit(client, sid, cid, assessment=value).status_code == 422
    value = assessment(); value['teeth'][0]['surfaces'][0]['root_id'] = 'nonexistent'
    with pytest.raises(ValidationError):
        Assessment.model_validate(value)
    value = assessment()['teeth'][0]; value['surfaces'][1]['surface'] = 'mesial'
    with pytest.raises(ValidationError):
        Tooth.model_validate(value)


def test_duplicate_ineligible_and_testing_cases(client):
    sid = study(client); case(client, sid)
    assert add_case(client, sid).status_code == 409
    assert add_case(client, sid, 2, split='Testing').status_code == 422
    cid = case(client, sid, seed=2, eligibility='excluded', exclusion_reason='Synthetic quality exclusion')
    complete(client, sid, cid)
    assert client.post(f'{PREFIX}/studies/{sid}/cases/{cid}/predictions', headers=auth('operator')).status_code == 422
    report = client.get(f'{PREFIX}/studies/{sid}/report', headers=auth('operator')).json()
    assert report['denominators']['excluded_cases'] == 2


@pytest.mark.parametrize('split', ['Training', 'Validation', 'development', 'Testing'])
def test_final_study_rejects_development_and_historical(client, split):
    sid = study(client, 'independent_final')
    assert add_case(client, sid, split=split, never_used_for_development=True).status_code == 422


def test_final_exposure_and_patient_overlap(client, monkeypatch):
    dev = study(client); case(client, dev, patient_group='group-1')
    final = study(client, 'independent_final')
    assert add_case(client, final, 2, split='independent_holdout', never_used_for_development=True, patient_group='group-1').status_code == 422
    monkeypatch.setattr(store, 'exposure_index', lambda: {'hashes': {store.pixel_hash(cv2.imdecode(np.frombuffer(pixels(2), np.uint8), 0))}, 'scanned': 1, 'complete': True})
    assert add_case(client, final, 2, split='independent_holdout', never_used_for_development=True).status_code == 422


def test_frozen_prediction_no_ground_truth_and_unavailable_safe(client, monkeypatch):
    sid = study(client); cid = case(client, sid); complete(client, sid, cid)
    base = f'{PREFIX}/studies/{sid}/cases/{cid}'
    assert client.post(base + '/predictions', headers=auth('expert-a')).status_code == 403
    prediction = client.post(base + '/predictions', headers=auth('operator'))
    assert prediction.status_code == 201, prediction.text
    assert prediction.json()['output']['segmentation']['ground_truth'] is None
    assert prediction.json()['checkpoint_identities']['maskrcnn']['sha256']
    assert client.post(base + '/predictions', headers=auth('operator')).status_code == 409
    cid2 = case(client, sid, seed=2); complete(client, sid, cid2)
    monkeypatch.setattr(api.tooth.ToothSegmentationService, 'predict', lambda *args: {'model_status': 'unavailable'})
    assert client.post(f'{PREFIX}/studies/{sid}/cases/{cid2}/predictions', headers=auth('operator')).status_code == 503
    assert store.latest(sid, 'prediction', cid2) is None


def test_checkpoint_change_blocks_inference(client):
    sid = study(client); cid = case(client, sid); complete(client, sid, cid)
    api.checkpoints('maskrcnn')['maskrcnn'].write_bytes(b'changed fixture')
    assert client.post(f'{PREFIX}/studies/{sid}/cases/{cid}/predictions', headers=auth('operator')).status_code == 409


def test_adjudication_preserves_original_ratings_and_invalidates_matching(client):
    sid = study(client); cid = case(client, sid); complete(client, sid, cid); base = f'{PREFIX}/studies/{sid}/cases/{cid}'
    prediction = client.post(base + '/predictions', headers=auth('operator')).json()
    reference = store.reference(sid, cid)
    matching = {'reference_id': reference['record_id'], 'prediction_id': prediction['record_id'], 'reason': 'Synthetic correspondence',
                'matches': [{'tooth_key': 'tooth-11', 'instance_id': 1, 'root_landmark_map': {}}]}
    assert client.post(base + '/matching', headers=auth('operator'), json=matching).status_code == 201
    before = client.get(f'{PREFIX}/studies/{sid}/report', headers=auth('operator')).json()
    assert before['ai_vs_expert']['quantitative']['mask']['mean_dice'] == 1
    payload = {'reference_review_ids': [r['record_id'] for r in store.submitted(sid, cid).values()], 'reason': 'Consensus retains uncertainty', 'assessment': assessment('uncertain')}
    assert client.post(base + '/adjudications', headers=auth('expert-a'), json=payload).status_code == 403
    assert client.post(base + '/adjudications', headers=auth('panel'), json=payload).status_code == 201
    assert len(store.events(sid, 'review', cid)) == 2
    after = client.get(f'{PREFIX}/studies/{sid}/report', headers=auth('operator')).json()
    assert after['ai_vs_expert']['quantitative']['mask']['n'] == 0
    assert after['exclusions_and_uncertainty']['reference_surface_states']['finding:uncertain'] == 1


def test_classification_known_example():
    result = metrics.classification(['yes', 'yes', 'no', 'no', 'uncertain'], ['yes', 'no', 'no', 'no', 'yes'], ['no', 'yes'], 'yes')
    assert result['confusion_matrix'] == [[2, 0], [1, 1]]
    assert result['accuracy'] == .75 and result['n'] == 4 and result['excluded'] == 1
    assert result['per_class']['yes']['precision'] == 1
    assert result['per_class']['yes']['recall'] == .5
    assert result['per_class']['yes']['specificity'] == 1
    assert result['per_class']['yes']['f1'] == pytest.approx(2/3)
    assert result['cohen_kappa'] == .5
    multi = metrics.classification(['a', 'b', 'c'], ['a', 'c', 'c'], ['a', 'b', 'c'])
    assert multi['accuracy'] == pytest.approx(2/3)


def test_continuous_landmark_and_mask_metrics():
    result = metrics.continuous([1, 2, 3], [2, 0, 5])
    assert result == {'n': 3, 'mae': 5/3, 'rmse': math.sqrt(3), 'bias': 1/3}
    assert metrics.landmark_error([[0, 0], [1, 1]], [[3, 4], [1, 1]], .2) == {'n': 2, 'mean_euclidean_error_px': 2.5, 'mean_error_mm': .5}
    assert metrics.overlap([1, 1, 0], [1, 0, 1]) == {'dice': .5, 'iou': 1/3}
    assert metrics.overlap([0], [0]) == {'dice': None, 'iou': None}
    with pytest.raises(ValueError):
        metrics.overlap([1], [1, 0])


def test_undefined_metrics_and_fleiss_and_cluster_ci():
    result = metrics.classification([], [], ['absent', 'present'])
    assert result['accuracy'] is None and result['cohen_kappa'] is None
    assert result['per_class']['present']['precision'] is None
    assert metrics.continuous([], [])['mae'] is None
    assert metrics.fleiss([['a', 'a', 'a'], ['b', 'b', 'b']], ['a', 'b'])['fleiss_kappa'] == 1
    assert metrics.fleiss([['a', 'b']], ['a', 'b'])['fleiss_kappa'] is None
    assert metrics.cluster_interval([1, 2], [None, None])['interval'] is None
    assert metrics.cluster_interval([1, 1, 1], ['p1', 'p1', 'p2'])['interval'] == [1, 1]


def test_report_denominators_single_expert_progression_and_export(client):
    sid = study(client, reviewers=['expert-a']); cid = case(client, sid)
    submit(client, sid, cid)
    case(client, sid, seed=2, eligibility='excluded', exclusion_reason='Fixture exclusion')
    q = client.post(f'{PREFIX}/studies/{sid}/questionnaires', headers=auth('expert-a'), json={'ratings': {str(i): None if i == 8 else 5 for i in range(1, 10)}, 'feedback': 'Synthetic usefulness response'})
    assert q.status_code == 201
    report = client.get(f'{PREFIX}/studies/{sid}/report', headers=auth('operator')).json()
    assert report['denominators']['eligible_reviewed_cases'] == 1 and report['denominators']['excluded_cases'] == 1
    assert report['inter_expert']['status'] == 'NOT ESTIMABLE: single reviewer'
    assert report['progression']['clinically_validated'] is False and report['progression']['predictive_accuracy'] is None
    assert report['questionnaire']['diagnostic_accuracy_evidence'] is False
    response = client.get(f'{PREFIX}/studies/{sid}/export', headers=auth('operator'))
    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    manifest = json.loads(archive.read('manifest.json'))
    assert manifest[0]['case_id'] in {cid, store.events(sid, 'case')[1]['case_id']}
    for name in archive.namelist():
        content = archive.read(name).decode()
        assert 'private-name' not in content and 'token_sha256' not in content and 'fixture-expert' not in content
        assert str(store.ROOT) not in content
    assert 'report.md' in archive.namelist()


def test_legacy_inference_bypass_is_blocked(client):
    sid = study(client); cid = case(client, sid)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as error:
        store.assert_legacy_ai_access(pixels())
    assert error.value.status_code == 403
    complete(client, sid, cid)
    with pytest.raises(HTTPException):
        store.assert_legacy_ai_access(pixels())


def test_final_report_rechecks_later_patient_overlap(client):
    final = study(client, 'independent_final'); cid = case(client, final, split='independent_holdout', never_used_for_development=True, patient_group='group-1')
    complete(client, final, cid)
    dev = study(client); case(client, dev, seed=2, patient_group='group-1')
    report = client.get(f'{PREFIX}/studies/{final}/report', headers=auth('operator')).json()
    assert report['denominators']['eligible_reviewed_cases'] == 0
    assert 'patient overlap' in json.dumps(report['exclusions_and_uncertainty'])


def test_eligibility_revisions_and_privacy_fields(client):
    sid = study(client); cid = case(client, sid, eligibility='unresolved', exclusion_reason='Pending provenance check')
    base = f'{PREFIX}/studies/{sid}/cases/{cid}'
    data = {'eligibility': 'eligible', 'reason': 'Provenance check documented'}
    assert client.post(base + '/eligibility', headers=auth('expert-a'), json=data).status_code == 403
    changed = client.post(base + '/eligibility', headers=auth('operator'), json=data)
    assert changed.status_code == 201
    assert store.case(sid, cid)['eligibility'] == 'eligible'
    assert store.events(sid, 'case', cid)[0]['eligibility'] == 'unresolved'
    assert client.post(base + '/eligibility', headers=auth('operator'), json=data).status_code == 409
    value = assessment(); value['patient_name'] = 'Forbidden extra field'
    assert submit(client, sid, cid, assessment=value).status_code == 422
    value = assessment(); value['comments'] = 'private@example.com'
    assert submit(client, sid, cid, assessment=value).status_code == 422
    q = {'ratings': {str(i): True for i in range(1, 10)}}
    assert client.post(f'{PREFIX}/studies/{sid}/questionnaires', headers=auth('expert-a'), json=q).status_code == 422


def test_connected_geometry_calibration_and_discrepancy_snapshot(client):
    # Directly append synthetic pipeline output in an isolated test store; never
    # import fabricated outputs through an application endpoint.
    sid = study(client); cid = case(client, sid); complete(client, sid, cid)
    base = f'{PREFIX}/studies/{sid}/cases/{cid}'
    fake = api.tooth.ToothSegmentationService().predict(cid, np.zeros((40, 50), dtype=np.uint8))
    points = [{'type': name, 'x': x, 'y': y, 'confidence': .9} for name, x, y in [
        ('CEJ-m', 11, 5), ('BL-m', 11, 10), ('RL-m', 11, 30),
        ('CEJ-d', 21, 5), ('BL-d', 21, 10), ('RL-d', 21, 30)]]
    prediction = store.append(sid, 'prediction', {'code': 'operator'}, {'output': {'segmentation': fake, 'landmarks': {'instances': [{'instance_id': 1, 'landmarks': points}]}}}, cid)
    reference = store.reference(sid, cid)
    matching = {'reference_id': reference['record_id'], 'prediction_id': prediction['record_id'], 'reason': 'Synthetic geometry pairing',
                'matches': [{'tooth_key': 'tooth-11', 'instance_id': 1, 'root_landmark_map': {'root-m': 'RL-m', 'root-d': 'RL-d'}}]}
    assert client.post(base + '/matching', headers=auth('operator'), json=matching).status_code == 201
    calibration = {'mm_per_pixel_x': .2, 'mm_per_pixel_y': .3, 'calibration_reference': 'fixture-calibration', 'verified_by': 'expert-a', 'reason': 'Synthetic known calibration'}
    assert client.post(base + '/calibration', headers=auth('operator'), json=calibration).status_code == 201
    report = client.get(f'{PREFIX}/studies/{sid}/report', headers=auth('operator')).json()
    quantitative = report['ai_vs_expert']['quantitative']
    assert quantitative['rbl']['mae'] == 0 and quantitative['rbl']['n'] == 2
    assert quantitative['landmark_cej']['mean_euclidean_error_px'] == 1
    assert quantitative['landmark_cej']['mean_error_mm'] == .2
    assert quantitative['landmark_cej']['calibrated_n'] == 2
    data = {'tooth_key': 'tooth-11', 'surface': 'mesial', 'component': 'landmark', 'category': 'landmark_localization_error', 'notes': 'Synthetic one-pixel difference'}
    result = client.post(base + '/discrepancies', headers=auth('expert-a'), json=data)
    assert result.status_code == 201
    assert result.json()['comparison_snapshot'][0]['error_px'] == 1
    assert result.json()['reference_id'] == reference['record_id']


def test_protocol_and_source_changes_fail_closed(client):
    sid = study(client); cid = case(client, sid)
    value = assessment(); value['cej_rule_confirmed'] = False
    assert submit(client, sid, cid, assessment=value).status_code == 422
    value = assessment(); value['teeth'][0]['surfaces'][0]['severity'] = 'invented-clinical-stage'
    assert submit(client, sid, cid, assessment=value).status_code == 422
    complete(client, sid, cid)
    path = store.image_path(sid, store.case(sid, cid)); path.write_bytes(pixels(20))
    report = client.get(f'{PREFIX}/studies/{sid}/report', headers=auth('operator')).json()
    assert report['denominators']['excluded_cases'] == 1
    assert client.get(f'{PREFIX}/studies/{sid}/cases/{cid}/image', headers=auth('expert-a')).status_code == 409


def test_local_exposure_index_and_missing_root_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PROJECT', tmp_path)
    monkeypatch.setattr(store, '_EXPOSURE_CACHE', None)
    roots = [tmp_path / 'datasets/sources/denpar/Dataset', tmp_path / 'datasets/prepared/project_dataset/raw', tmp_path / 'datasets/sources/perio_kpt/extracted']
    for index, root in enumerate(roots):
        root.mkdir(parents=True)
        (root / 'synthetic.png').write_bytes(pixels(index))
    result = store.exposure_index()
    assert result['complete'] is True and result['scanned'] == 3
    assert store.pixel_hash(cv2.imdecode(np.frombuffer(pixels(0), np.uint8), 0)) in result['hashes']
    # Change only this synthetic source fixture; no project dataset is touched.
    (roots[2] / 'synthetic.png').unlink()
    assert store.exposure_index()['complete'] is False


def test_unpaired_metric_input_is_rejected():
    for function in (metrics.continuous, metrics.landmark_error, metrics.cluster_interval):
        with pytest.raises(ValueError):
            function([1, 2], [1])
