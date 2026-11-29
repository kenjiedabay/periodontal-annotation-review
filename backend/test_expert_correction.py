import copy
import io
import json
import zipfile

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app import expert_correction as e


@pytest.fixture
def client(tmp_path, monkeypatch):
    item = {'case_id': 'denpar-Training-1', 'source_id': '1', 'partition': 'Training',
            'image_hash': 'image-hash', 'annotation_hash': 'annotation-hash', 'width': 100, 'height': 100}
    frozen = tmp_path / 'batch.json'
    frozen.write_text(json.dumps({'batch_id': 'test-batch', 'entries': [item]}))
    monkeypatch.setattr(e, 'MANIFEST', frozen)
    monkeypatch.setattr(e, 'ROOT', tmp_path)
    monkeypatch.setattr(e, 'RECORDS', tmp_path / 'records')
    monkeypatch.setattr(e.dataset, 'detail', lambda _: item.copy())
    monkeypatch.setattr(e.dataset.association_review, '_association', lambda *_: {
        'landmark_proposals': [{'source_annotation_id': 'source-cej', 'landmark_type': 'cej', 'original_coordinate': [20, 30]},
                               {'source_annotation_id': 'source-apex', 'landmark_type': 'apex', 'original_coordinate': [20, 80]}],
        'bone_line_proposals': [{'source_polyline_id': 'source-line', 'original_points': [[5, 45], [40, 45]]}]})
    image = tmp_path / 'source.jpg'; image.write_bytes(b'test-only-source')
    monkeypatch.setattr(e.dataset, 'entry', lambda _: item)
    monkeypatch.setattr(e.dataset, 'source', lambda _: (image, 'image-hash'))
    app = FastAPI(); app.include_router(e.router)
    return TestClient(app)


def submission(**changes):
    marks = e.source_detail('denpar-Training-1')['annotations']
    for mark in marks:
        mark.update(tooth_ids=['11'], surface='whole_tooth' if mark['label'] == 'apex' else 'mesial', reviewed=True)
    return {'reviewer': 'test-expert', 'image_hash': 'image-hash', 'annotation_hash': 'annotation-hash',
            'annotations': marks, 'quality': 'suitable', 'decision': 'draft', **changes}


URL = '/api/expert-correction/cases/denpar-Training-1/records'


def test_edit_approve_resume_export(client):
    body = submission(); body['annotations'][0]['points'] = [[23, 34]]
    draft = client.post(URL, json=body)
    assert draft.status_code == 201, draft.text
    record = draft.json()
    assert record['comparison']['items'][0]['mean_vertex_displacement_px'] == 5
    assert record['source_annotations'][0]['points'] == [[20, 30]]
    body.update(parent_id=record['record_id'], decision='approved')
    approved = client.post(URL, json=body)
    assert approved.status_code == 201, approved.text
    loaded = client.get('/api/expert-correction/cases/denpar-Training-1?reviewer=test-expert').json()
    assert loaded['latest']['annotations'][0]['points'] == [[23, 34]]
    assert loaded['version_count'] == 2
    assert loaded['latest']['review_mode'] == 'assisted_correction'
    assert loaded['latest']['clinical_validation'] is False
    exported = client.get('/api/expert-correction/export?reviewer=test-expert')
    assert exported.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['approved_cases'] == 1
        assert manifest['training_authorized'] is False
        assert manifest['entries'][0]['partition'] == 'Training'
        assert manifest['entries'][0]['image_path'] == 'source.jpg'
        annotations = json.loads(archive.read('annotations.jsonl'))
        assert 'clinical' not in annotations
        assert annotations['comparison']['is_model_performance'] is False
        assert b'23.0,34.0' in archive.read('annotations.csv')
        assert json.loads(archive.read('readiness.json'))['progression_forecast']['status'] == 'BLOCKED'


def test_stale_versions_and_export_latest_only(client):
    body = submission(decision='approved')
    saved = client.post(URL, json=body).json()
    assert client.post(URL, json=body).status_code == 409
    body.update(parent_id=saved['record_id'], decision='draft')
    assert client.post(URL, json=body).status_code == 201
    assert client.get('/api/expert-correction/export?reviewer=test-expert').status_code == 409
    assert len(list(e.RECORDS.rglob('*.json'))) == 2
    assert client.get('/api/expert-correction/batch?reviewer=other-expert').json()['entries'][0]['latest'] is None


@pytest.mark.parametrize('change', ['out_of_bounds', 'missing_source', 'duplicate', 'wrong_type', 'no_tooth', 'uncertain', 'unreviewed', 'no_visible', 'wrong_scope'])
def test_approval_guards(client, change):
    body = submission(decision='approved')
    mark = body['annotations'][0]
    if change == 'out_of_bounds': mark['points'] = [[100, 20]]
    if change == 'missing_source': body['annotations'].pop()
    if change == 'duplicate': body['annotations'].append(copy.deepcopy(mark))
    if change == 'wrong_type': mark['label'] = 'apex'
    if change == 'no_tooth': mark['tooth_ids'] = []
    if change == 'uncertain': mark.update(state='uncertain', points=[], note='Ambiguous')
    if change == 'unreviewed': mark['reviewed'] = False
    if change == 'no_visible':
        for item in body['annotations']: item.update(state='not_visible', points=[], note='Not visible')
    if change == 'wrong_scope': body['annotations'][-1]['surface'] = 'interproximal'
    assert client.post(URL, json=body).status_code == 422


def test_nonvisible_rejected_and_added_geometry(client):
    body = submission(decision='approved')
    body['annotations'][0].update(state='not_visible', points=[], note='Obscured CEJ')
    body['annotations'].append({'annotation_id': 'expert-added', 'label': 'bone_crest', 'points': [[22, 44]],
                                'tooth_ids': ['11'], 'surface': 'mesial', 'reviewed': True})
    saved = client.post(URL, json=body)
    assert saved.status_code == 201, saved.text
    assert saved.json()['annotations'][0]['points'] == []
    body['annotations'][0]['points'] = [[20, 30]]
    assert client.post(URL, json=body).status_code == 422


def test_source_blinding_and_partition_gates(client, monkeypatch):
    def blocked(_): raise HTTPException(403, 'Independent reference not locked')
    monkeypatch.setattr(e.dataset, 'detail', blocked)
    assert client.get('/api/expert-correction/cases/denpar-Training-1?reviewer=test-expert').status_code == 403
    assert client.get('/api/expert-correction/cases/denpar-Testing-1?reviewer=test-expert').status_code == 404
    assert client.get('/api/expert-correction/batch?reviewer=../outside').status_code == 422


def test_changed_source_blocked(client, monkeypatch):
    body = submission()
    original = e.dataset.detail('anything')
    monkeypatch.setattr(e.dataset, 'detail', lambda _: {**original, 'annotation_hash': 'changed'})
    assert client.post(URL, json=body).status_code == 409


def test_clinical_evidence_does_not_unlock_training(client):
    clinical = {'patient_group_id': 'anon-1', 'clinician_id': 'clinician-1', 'record_reference': 'chart-1',
                'examination_date': '2025-01-01', 'diagnosis': 'periodontitis', 'stage': 'II', 'grade': 'not_available',
                'visits': [{'record_reference': 'chart-1', 'visit_date': '2025-01-01', 'tooth_fdi': '11', 'site': 'MB', 'cal_mm': 3},
                           {'record_reference': 'chart-2', 'visit_date': '2026-01-01', 'tooth_fdi': '11', 'site': 'MB', 'cal_mm': 4}]}
    result = client.post(URL, json=submission(decision='approved', clinical=clinical))
    assert result.status_code == 201, result.text
    status = result.json()['clinical_evidence_status']
    assert status['diagnosis'] == 'UNVERIFIED'
    assert status['severity'] == 'UNVERIFIED'
    assert status['progression_forecast'] == 'BLOCKED'
    assert status['longitudinal_pairs'][0]['interval_days'] == 365
    assert status['longitudinal_pairs'][0]['cal_change_mm'] == 1
    assert client.get('/api/expert-correction/batch?reviewer=test-expert').json()['readiness']['disease_detection']['status'] == 'BLOCKED'


def test_clinical_missing_reference_and_cross_site(client):
    assert client.post(URL, json=submission(clinical={'diagnosis': 'periodontitis'})).status_code == 422
    assert client.post(URL, json=submission(clinical={'stage': 'III'})).status_code == 422
    evidence = {'visits': [{'tooth_fdi': '11', 'site': 'MB', 'visit_date': '2025-01-01', 'cal_mm': 3},
                           {'tooth_fdi': '12', 'site': 'MB', 'visit_date': '2026-01-01', 'cal_mm': 5}]}
    assert not e.clinical_status(evidence)['longitudinal_pairs']
