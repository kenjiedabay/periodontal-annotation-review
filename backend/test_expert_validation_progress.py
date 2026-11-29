"""Progress must not release cases or reveal independent assessment contents."""
from test_expert_validation import client, study, case, complete, submit, auth, assessment, PREFIX
from test_historical_expert_pilot import historical, historical_case
from app import expert_validation_store as store


def get_progress(client, sid, actor='operator'):
    r = client.get(f'{PREFIX}/studies/{sid}/progress', headers=auth(actor))
    assert r.status_code == 200, r.text
    return r.json()


def test_progress_is_read_only_and_blinded(client):
    sid = historical(client); cid = historical_case(client, sid)
    submit(client, sid, cid, 'expert-a')
    before = store.events(sid)
    status = get_progress(client, sid, 'expert-b')
    assert status['counts']['unique_images'] == 1
    assert status['counts']['expected_assignments'] == 2
    assert status['counts']['submitted_assignments'] == 1
    assert status['counts']['own_submitted'] == 0
    assert status['scoring_message'] == 'Waiting for independent reviews.'
    assert not status['protocol_allows_scoring']
    assert 'assessment' not in str(status) and 'tooth-11' not in str(status)
    assert store.events(sid) == before
    assert client.get(f'{PREFIX}/studies/{sid}/progress', headers=auth('outsider')).status_code == 403
    assert client.get(f'{PREFIX}/studies/{sid}/progress').status_code == 401
    submit(client, sid, cid, 'expert-b')
    assert 'adjudication is still required' in get_progress(client, sid)['scoring_message']
    assert store.events(sid, 'release', cid) == []


def test_empty_and_legacy_study_progress_does_not_invent_readiness(client):
    sid = study(client)
    status = get_progress(client, sid)
    assert status['protocol_allows_scoring'] is True  # unchanged optional-adjudication policy
    assert status['has_evaluation_cases'] is False
    assert status['counts']['unique_images'] == 0
    assert 'No evaluation data' in status['scoring_message']
    cid = case(client, sid); complete(client, sid, cid)
    assert get_progress(client, sid)['counts']['awaiting_adjudication'] == 1
    assert get_progress(client, sid)['protocol_allows_scoring'] is True
    assert store.events(sid, 'release', cid) == []


def test_progress_reports_stale_matching_without_changing_scoring_policy(client):
    sid = study(client); cid = case(client, sid); complete(client, sid, cid)
    base = f'{PREFIX}/studies/{sid}/cases/{cid}'
    prediction = client.post(base + '/predictions', headers=auth('operator')).json()
    reference = store.reference(sid, cid)
    matching = client.post(base + '/matching', headers=auth('operator'), json={
        'reference_id': reference['record_id'], 'prediction_id': prediction['record_id'],
        'reason': 'Synthetic matching', 'matches': [{'tooth_key': 'tooth-11', 'instance_id': 1}]} )
    assert matching.status_code == 201
    assert get_progress(client, sid)['counts']['stale_correspondence'] == 0
    adjudication = client.post(base + '/adjudications', headers=auth('panel'), json={
        'reason': 'Synthetic changed reference', 'reference_review_ids': [r['record_id'] for r in store.submitted(sid, cid).values()], 'assessment': assessment()})
    assert adjudication.status_code == 201
    status = get_progress(client, sid)
    assert status['counts']['stale_correspondence'] == 1
    assert 'must be reconfirmed' in status['scoring_message']
    assert status['protocol_allows_scoring'] is True


def test_exclusions_and_source_integrity_are_visible(client):
    sid = study(client); cid = case(client, sid, eligibility='excluded', exclusion_reason='Synthetic exclusion')
    status = get_progress(client, sid)
    assert status['counts']['excluded_cases'] == 1
    assert status['counts']['eligible_cases'] == 0
    other = case(client, sid, seed=2)
    store.image_path(sid, store.case(sid, other)).unlink()
    status = get_progress(client, sid)
    assert status['counts']['unresolved_cases'] == 1
    assert status['counts']['eligible_cases'] == 0
