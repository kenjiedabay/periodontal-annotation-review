"""Synthetic API tests; no real expert accounts or reference labels are created."""
import json
import io
import zipfile

from test_expert_validation import client, auth, study, case, add_case, submit, complete, assessment, PREFIX
from app import expert_validation_store as store
from app.historical_expert_pilot import prepare, PURPOSE, KPT, DENPAR


def historical(client, required=True):
    response = client.post(PREFIX + '/studies', headers=auth('operator'), json={
        'title': 'Synthetic historical pilot', 'purpose': PURPOSE,
        'reviewers': ['expert-a', 'expert-b'], 'adjudicators': ['panel'],
        'protocol': {'version': 'historical-pilot-v1', 'instructions': 'Synthetic protocol for historical review tests only.',
                     'approved_by': 'expert-a', 'approval_reference': 'fixture', 'reference_reviewer': 'expert-a',
                     'require_adjudication_before_scoring': required}})
    assert response.status_code == 201, response.text
    return response.json()['study_id']


def historical_case(client, sid, **updates):
    return case(client, sid, split='Testing', original_partition='Testing',
                known_exposure_history='Previously evaluated historical test', selection_criteria='Synthetic deterministic selection', **updates)


def test_historical_mode_preserves_provenance_guards_and_blinding(client, monkeypatch):
    sid = historical(client)
    monkeypatch.setattr(store, 'exposure_index', lambda: {'hashes': set(), 'complete': False, 'scope': 'incomplete fixture'})
    cid = historical_case(client, sid)
    row = store.case(sid, cid)
    assert row['split'] == row['original_partition'] == 'Testing'
    assert row['patient_group'] is None and row['patient_independence'] == 'UNVERIFIED'
    assert row['exposure_screen']['complete'] is False
    assert not store.eligibility(store.study(sid), row)
    assert add_case(client, sid, split='Testing').status_code == 422
    duplicate = add_case(client, sid, split='Testing', original_partition='Testing', known_exposure_history='Exposed', selection_criteria='Fixture')
    assert duplicate.status_code == 409
    for who in ['expert-a', 'expert-b']:
        rows = client.get(f'{PREFIX}/studies/{sid}/cases', headers=auth(who)).json()
        assert [r['case_id'] for r in rows] == [cid]
        assert 'manifest' not in rows[0]
    first = submit(client, sid, cid).json()
    hidden = client.get(f'{PREFIX}/studies/{sid}/cases', headers=auth('expert-b')).json()[0]
    assert hidden['own_latest'] is None and hidden['own_history'] == []
    assert client.get(f'{PREFIX}/studies/{sid}/cases/{cid}/comparison', headers=auth('expert-a')).status_code == 403
    second = submit(client, sid, cid, 'expert-b').json()
    assert first['record_id'] != second['record_id'] and first['blind'] and second['blind']
    final = study(client, 'independent_final')
    assert add_case(client, final, seed=4, split='independent_holdout', never_used_for_development=True).status_code == 422
    legacy = study(client)
    assert add_case(client, legacy, seed=5, split='Testing').status_code == 422


def test_required_adjudication_blocks_scores_and_export_comparisons(client):
    sid = historical(client); cid = historical_case(client, sid)
    base = f'{PREFIX}/studies/{sid}'
    complete(client, sid, cid)
    assert client.post(base + f'/cases/{cid}/predictions', headers=auth('operator')).status_code == 201
    report = client.get(base + '/report', headers=auth('operator')).json()
    assert report['scoring_status'] == 'BLOCKED'
    assert report['ai_vs_expert']['quantitative']['mask']['mean_dice'] is None
    assert report['denominators']['expected_review_assignments'] == 2
    assert report['dataset_counts'] == {'synthetic': 1}
    assert 'Workload-based' in report['evaluation_label']
    export = client.get(base + '/export', headers=auth('operator'))
    with zipfile.ZipFile(io.BytesIO(export.content)) as archive:
        assert json.loads(archive.read('comparisons.json')) == []
        assert len(json.loads(archive.read('expert_annotations.json'))) == 2
        assert json.loads(archive.read('manifest.json'))[0]['split'] == 'Testing'
    submissions = list(store.submitted(sid, cid).values())
    adjudication = client.post(base + f'/cases/{cid}/adjudications', headers=auth('panel'), json={
        'reason': 'Synthetic adjudication rationale', 'reference_review_ids': [r['record_id'] for r in submissions], 'assessment': assessment()})
    assert adjudication.status_code == 201, adjudication.text
    report = client.get(base + '/report', headers=auth('operator')).json()
    assert report['scoring_status'] == 'AVAILABLE_FOR_COMPATIBLE_ANNOTATIONS'
    assert report['reference_versions'][0]['record_id'] == adjudication.json()['record_id']
    assert len(store.events(sid, 'review', cid)) == 2
    prediction = store.latest(sid, 'prediction', cid)
    matched = client.post(base + f'/cases/{cid}/matching', headers=auth('operator'), json={
        'reference_id': adjudication.json()['record_id'], 'prediction_id': prediction['record_id'],
        'reason': 'Synthetic explicit tooth correspondence', 'matches': [{'tooth_key': 'tooth-11', 'instance_id': 1}]})
    assert matched.status_code == 201, matched.text
    assert client.get(base + '/report', headers=auth('operator')).json()['ai_vs_expert']['quantitative']['mask']['mean_dice'] is not None
    second_case = historical_case(client, sid, seed=2)
    blocked = client.get(base + '/report', headers=auth('operator')).json()
    assert blocked['scoring_status'] == 'BLOCKED'
    assert blocked['ai_vs_expert']['quantitative']['mask']['mean_dice'] is None
    assert second_case in [r['case_id'] for r in blocked['scoring_blockers']]


def test_unresolved_discrepancy_blocks_required_scoring(client):
    sid = historical(client); cid = historical_case(client, sid); complete(client, sid, cid)
    reviews = store.submitted(sid, cid)
    base = f'{PREFIX}/studies/{sid}/cases/{cid}'
    response = client.post(base + '/adjudications', headers=auth('panel'), json={
        'reason': 'Synthetic panel reference', 'reference_review_ids': [r['record_id'] for r in reviews.values()], 'assessment': assessment()})
    assert response.status_code == 201
    dispute = client.post(base + '/discrepancies', headers=auth('panel'), json={
        'component': 'image_quality', 'category': 'image_quality_limitation', 'notes': 'Synthetic unresolved issue'})
    assert dispute.status_code == 201, dispute.text
    assert 'Unresolved discrepancies' in store.scoring_blockers(sid)[0]['reasons']


def test_optional_adjudication_retains_legacy_policy(client):
    sid = historical(client, required=False); cid = historical_case(client, sid)
    complete(client, sid, cid)
    assert store.scoring_blockers(sid) == []
    assert store.reference(sid, cid)['kind'] == 'review'


def test_manifest_missing_sources_shortfall_and_determinism(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'ROOT', tmp_path / 'studies')
    first = prepare(tmp_path)
    assert first == prepare(tmp_path)
    assert first['shortfall'] == {'perio_kpt': 18, 'denpar': 12}
    assert first['unique_images'] == 0 and len(first['issues']) == 2


def test_manifest_verified_files_duplicates_and_hash_changes(tmp_path, monkeypatch):
    from test_expert_validation import pixels
    monkeypatch.setattr(store, 'ROOT', tmp_path / 'studies')
    raw = pixels(); (tmp_path / 'image.png').write_bytes(raw)
    for relative in [KPT, DENPAR]:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
    kpt = {'holdout_image_ids': ['one', 'two'], 'sources': [
        {'partition': 'holdout', 'image_id': name, 'image_path': 'image.png', 'image_sha256': store.digest(raw)} for name in ['one', 'two']]}
    (tmp_path / KPT).write_text(json.dumps(kpt)); (tmp_path / DENPAR).write_text(json.dumps({'entries': []}))
    result = prepare(tmp_path)
    assert result['unique_images'] == 1 and result['shortfall']['perio_kpt'] == 17
    assert 'Duplicate' in result['issues'][0]['reason']
    assert result['selected'][0]['patient_group'] is None
    assert result == prepare(tmp_path)
    (tmp_path / 'image.png').write_bytes(pixels(9))
    assert prepare(tmp_path)['unique_images'] == 0
    (tmp_path / 'image.png').unlink()
    assert prepare(tmp_path)['unique_images'] == 0
