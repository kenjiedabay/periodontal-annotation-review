from fastapi.testclient import TestClient
from test_expert_validation import assessment, case, client, PREFIX, study


def test_local_identity_keeps_roles_and_assignments(client):
    sid = study(client)
    with TestClient(client.app, client=('127.0.0.1', 12345)) as local:
        accounts = local.get(PREFIX + '/local-accounts')
        assert accounts.status_code == 200
        assert 'token_sha256' not in accounts.text
        headers = {'Authorization': 'Local expert-a'}
        assert local.get(PREFIX + '/session', headers=headers).json()['code'] == 'expert-a'
        assert local.get(PREFIX + '/accounts', headers=headers).status_code == 403
        assert local.get(f'{PREFIX}/studies/{sid}/cases', headers={'Authorization': 'Local outsider'}).status_code == 403
        assert local.get(PREFIX + '/session', headers={'Authorization': 'Local missing'}).status_code == 401
        assert local.get(PREFIX + '/local-accounts', headers={'Origin': 'https://example.com'}).status_code == 403


def test_expert_name_opens_local_reviewer_identity(client):
    sid = study(client)
    with TestClient(client.app, client=('127.0.0.1', 12345)) as local:
        response = local.post(PREFIX + '/name-session', json={'name': '  dr. synthetic   EXPERT-A '})
        assert response.status_code == 200
        assert response.json() == {'reviewer_code': 'expert-a', 'display_name': 'Dr. Synthetic expert-a', 'identity_status': 'VERIFIED'}
        created = local.post(PREFIX + '/name-session', json={'name': '  New   Expert '})
        assert created.status_code == 200
        identity = created.json()['reviewer_code']
        assert identity.startswith('self-') and created.json()['identity_status'] == 'SELF-REPORTED / UNVERIFIED'
        resumed = local.post(PREFIX + '/name-session', json={'name': 'new expert'})
        assert resumed.json()['reviewer_code'] == identity
        headers = {'Authorization': 'Local ' + identity}
        assert local.get(f'{PREFIX}/studies/{sid}/cases', headers=headers).status_code == 403


def test_nonlocal_clients_cannot_select_accounts(client):
    assert client.get(PREFIX + '/local-accounts').status_code == 403
    assert client.get(PREFIX + '/session', headers={'Authorization': 'Local operator'}).status_code == 403
    assert client.post(PREFIX + '/name-session', json={'name': 'Dr. Synthetic expert-a'}).status_code == 403


def test_provisioned_remote_reviewer_can_open_frozen_quiz(client):
    headers = {'Authorization': 'Bearer fixture-remote-quiz'}
    session = client.get(PREFIX + '/session', headers=headers)
    assert session.status_code == 200
    assert session.json()['expert_quiz'] is True
    studies = client.get(PREFIX + '/studies', headers=headers)
    assert studies.status_code == 200
    assert studies.json()[0]['study_id'] == 'local-historical-pilot-v1'
    cases = client.get(PREFIX + '/studies/local-historical-pilot-v1/cases', headers=headers)
    assert cases.status_code == 200
    assert len(cases.json()) == 60


def test_invalid_remote_access_code_is_rejected(client):
    response = client.get(PREFIX + '/session', headers={'Authorization': 'Bearer not-a-real-code'})
    assert response.status_code == 401
    assert response.json()['detail'] == 'Invalid access token'


def test_named_local_expert_uses_dataset_quiz_validation(client):
    sid = study(client); cid = case(client, sid, dataset_code='perio_kpt')
    value = assessment(); value['quiz_answers'] = {}
    with TestClient(client.app, client=('127.0.0.1', 12345)) as local:
        response = local.post(f'{PREFIX}/studies/{sid}/cases/{cid}/reviews', headers={'Authorization': 'Local expert-a'},
                              json={'parent_id': None, 'decision': 'submitted', 'assessment': value})
        assert response.status_code == 422
        assert 'dataset questions' in response.json()['detail']
