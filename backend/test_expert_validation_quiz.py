from test_expert_validation import client, study, case, submit, auth, PREFIX, complete


def test_category_metadata_preserves_blinding(client):
    sid = study(client)
    cid = case(client, sid, dataset_code='perio_kpt')
    case(client, sid, seed=2, dataset_code='denpar')
    case(client, sid, seed=3, dataset_code='unknown')
    assert submit(client, sid, cid).status_code == 201
    rows = client.get(f'{PREFIX}/studies/{sid}/cases', headers=auth('expert-b')).json()
    assert [r['dataset_category'] for r in rows].count('perio_kpt') == 1
    assert {r['dataset_category'] for r in rows} == {'perio_kpt', 'denpar', None}
    assert all(r['own_latest'] is None and r['own_history'] == [] and 'manifest' not in r for r in rows)
    assert client.get(f'{PREFIX}/studies/{sid}/cases', headers=auth('outsider')).status_code == 403


def test_navigation_lock_metadata_is_read_only(client):
    from app import expert_validation_store as store
    sid = study(client)
    cid = case(client, sid, dataset_code='Perio-KPT')
    complete(client, sid, cid)
    url = f'{PREFIX}/studies/{sid}/cases'
    row = client.get(url, headers=auth('expert-a')).json()[0]
    assert row['dataset_category'] == 'perio_kpt'
    assert row['review_locked'] is False
    assert store.events(sid, 'release', cid) == []
    assert client.get(f'{url}/{cid}/comparison', headers=auth('operator')).status_code == 200
    assert client.get(url, headers=auth('expert-a')).json()[0]['review_locked'] is True
