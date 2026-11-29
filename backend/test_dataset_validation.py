import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app import dataset_validation as d


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(d, 'RECORDS', tmp_path / 'reviews')
    monkeypatch.setattr(d, 'catalog', lambda: [dict(case_id='case-1', dataset='DenPAR', partition='Training', sampling='Targeted pilot', source_id='1')])
    monkeypatch.setattr(d, 'detail', lambda _: {'image_hash': 'image-a', 'annotation_hash': 'labels-a'})
    app = FastAPI()
    app.include_router(d.router)
    return TestClient(app)


def body(**changes):
    return dict(reviewer='expert-01', image_hash='image-a', annotation_hash='labels-a',
                task='annotation_review', quality='suitable', correspondence='correct',
                accuracy='acceptable', completeness='complete', **changes)


def test_versions_resume_and_export(client):
    draft = client.post('/api/dataset-validation/cases/case-1/reviews', json=body()).json()
    final = client.post('/api/dataset-validation/cases/case-1/reviews', json=body(parent_id=draft['record_id'], decision='approved'))
    assert final.status_code == 201
    latest = client.get('/api/dataset-validation/queue?reviewer=expert-01').json()['entries'][0]['latest']
    assert latest['decision'] == 'approved'
    assert latest['clinical_validation'] is False
    exported = client.get('/api/dataset-validation/export?reviewer=expert-01').json()
    assert len(exported['history']) == 2
    assert client.get('/api/dataset-validation/queue?reviewer=expert-02').json()['entries'][0]['latest'] is None
    assert len(list(d.RECORDS.rglob('*.json'))) == 2


def test_conflicts_and_changed_source(client):
    assert client.post('/api/dataset-validation/cases/case-1/reviews', json=body()).status_code == 201
    assert client.post('/api/dataset-validation/cases/case-1/reviews', json=body()).status_code == 409
    data = body(); data['image_hash'] = 'changed'
    assert client.post('/api/dataset-validation/cases/case-1/reviews', json=data).status_code == 409


def test_decision_gates_and_reviewer_paths(client):
    data = body(decision='approved'); data['accuracy'] = 'cannot_assess'
    assert client.post('/api/dataset-validation/cases/case-1/reviews', json=data).status_code == 422
    assert client.post('/api/dataset-validation/cases/case-1/reviews', json=body(decision='uncertain')).status_code == 422
    data = body(); data['reviewer'] = '../escape'
    assert client.post('/api/dataset-validation/cases/case-1/reviews', json=data).status_code == 422
    assert client.get('/api/dataset-validation/queue?reviewer=../escape').status_code == 422
    assert client.post('/api/dataset-validation/cases/Testing-1/reviews', json=body()).status_code == 404


def test_image_requires_exact_manifest_hash(tmp_path, monkeypatch):
    image = tmp_path / 'source.jpg'; Image.new('RGB', (12, 10)).save(image)
    monkeypatch.setattr(d, 'ROOT', tmp_path)
    monkeypatch.setattr(d.association_review, '_association', lambda *_: {'source_image_path': 'source.jpg', 'source_image_sha256': d.digest(image)})
    row = dict(dataset='DenPAR', partition='Training', source_id='1')
    assert d.source(row)[0] == image
    monkeypatch.setattr(d.association_review, '_association', lambda *_: {'source_image_path': 'source.jpg', 'source_image_sha256': 'wrong'})
    with pytest.raises(d.HTTPException) as error:
        d.source(row)
    assert error.value.status_code == 409
