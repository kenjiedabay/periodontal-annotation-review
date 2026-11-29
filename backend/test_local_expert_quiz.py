"""Local quiz assignment tests using frozen real manifests and isolated review output."""
from fastapi.testclient import TestClient

from app import local_expert_quiz
from test_expert_validation import client, PREFIX, assessment as complete_assessment


def start(local, name):
    result = local.post(PREFIX + '/name-session', json={'name': name})
    assert result.status_code == 200, result.text
    return {'Authorization': 'Local ' + result.json()['reviewer_code']}


def test_manifest_assignment_images_and_name_scoped_resume(client, tmp_path, monkeypatch):
    monkeypatch.setattr(local_expert_quiz, 'RECORDS', tmp_path / 'reviews')
    with TestClient(client.app, client=('127.0.0.1', 12345)) as local:
        alpha = start(local, 'Manifest Expert Alpha')
        studies = local.get(PREFIX + '/studies', headers=alpha).json()
        assert [row['study_id'] for row in studies] == [local_expert_quiz.STUDY_ID]
        url = f"{PREFIX}/studies/{local_expert_quiz.STUDY_ID}/cases"
        rows = local.get(url, headers=alpha).json()
        assert len(rows) == 60
        assert sum(row['dataset_category'] == 'perio_kpt' for row in rows) == 18
        assert sum(row['dataset_category'] == 'denpar' for row in rows) == 12
        assert sum(row['dataset_category'] == 'brar' for row in rows) == 15
        assert sum(row['dataset_category'] == 'gingivitis_mgi' for row in rows) == 15
        brar = [row for row in rows if row['dataset_category'] == 'brar']
        assert all(row['age_years'] for row in brar)
        assert all('published_level' not in row for row in brar)
        brar_image = local.get(f"{url}/{brar[0]['case_id']}/image", headers=alpha)
        assert brar_image.status_code == 200 and brar_image.content
        brar_assessment = complete_assessment()
        brar_assessment['teeth'][0]['annotation_provenance'] = 'expert_created'
        for surface in brar_assessment['teeth'][0]['surfaces']:
            surface['annotation_provenance'] = 'expert_created'
        loss = 20.0
        brar_value = loss / brar[0]['age_years']
        brar_assessment['quiz_answers'] = {'maximum_loss_fdi': '11', 'maximum_loss_surface': 'mesial',
                                           'bone_loss_percent': str(loss), 'reviewer_brar': str(brar_value),
                                           'reviewer_level': '1' if brar_value < .25 else '2' if brar_value <= 1 else '3'}
        brar_saved = local.post(f"{url}/{brar[0]['case_id']}/reviews", headers=alpha,
                                json={'parent_id': None, 'decision': 'submitted', 'assessment': brar_assessment})
        assert brar_saved.status_code == 201, brar_saved.text
        brar_assessment['teeth'][0]['annotation_provenance'] = 'expert_corrected'
        for surface in brar_assessment['teeth'][0]['surfaces']:
            surface['annotation_provenance'] = 'expert_corrected'
        corrected = local.post(f"{url}/{brar[0]['case_id']}/reviews", headers=alpha,
                               json={'parent_id': brar_saved.json()['record_id'], 'decision': 'submitted',
                                     'revision_reason': 'Synthetic correction provenance test',
                                     'assessment': brar_assessment})
        assert corrected.status_code == 201, corrected.text
        mgi = next(row for row in rows if row['dataset_category'] == 'gingivitis_mgi')
        mgi_image = local.get(f"{url}/{mgi['case_id']}/image", headers=alpha)
        assert mgi_image.status_code == 200 and mgi_image.content
        mgi_assessment = {'quality': 'suitable', 'assessability': 'assessable',
                          'uncertainty_reasons': [], 'comments': '', 'teeth': [],
                          'cej_rule_confirmed': False,
                          'quiz_answers': {'highest_visible_mgi': 'MGI2',
                                           'inflammation_distribution': 'localized',
                                           'assessment_confidence': 'moderate'}}
        mgi_saved = local.post(f"{url}/{mgi['case_id']}/reviews", headers=alpha,
                               json={'parent_id': None, 'decision': 'submitted', 'assessment': mgi_assessment})
        assert mgi_saved.status_code == 201, mgi_saved.text
        audit = local.get(f"{PREFIX}/studies/{local_expert_quiz.STUDY_ID}/annotation-audit", headers=alpha)
        assert audit.status_code == 200, audit.text
        coverage = audit.json()['localized_radiographic_bone_loss']
        assert coverage['positive'] == 1 and coverage['negative'] == 1
        assert coverage['expert_created'] == 0 and coverage['expert_corrected'] == 2
        assert audit.json()['derived_rbl']['available'] == 2
        first = next(row for row in rows if row['dataset_category'] == 'perio_kpt')
        image = local.get(f"{url}/{first['case_id']}/image", headers=alpha)
        assert image.status_code == 200 and image.content
        assessment = {'quality': 'unusable', 'assessability': 'not_assessable',
                      'uncertainty_reasons': ['Landmarks cannot be assessed'], 'comments': '',
                       'teeth': [], 'cej_rule_confirmed': False, 'quiz_answers': {}}
        saved = local.post(f"{url}/{first['case_id']}/reviews", headers=alpha,
                           json={'parent_id': None, 'decision': 'submitted', 'assessment': assessment})
        assert saved.status_code == 201, saved.text
        assert saved.json()['expert_name'] == 'Manifest Expert Alpha'
        resumed = local.get(url, headers=start(local, ' manifest expert alpha ')).json()
        assert next(row for row in resumed if row['case_id'] == first['case_id'])['own_latest']['record_id'] == saved.json()['record_id']
        beta = local.get(url, headers=start(local, 'Manifest Expert Beta')).json()
        assert next(row for row in beta if row['case_id'] == first['case_id'])['own_latest'] is None
        pattern_indeterminate_case = next(row for row in rows if row['dataset_category'] == 'perio_kpt' and row['case_id'] != first['case_id'])
        pattern_indeterminate = complete_assessment()
        pattern_indeterminate['quiz_answers'] = {
            'tooth_identity': 'correct', 'cej_landmark': 'correct', 'crest_landmark': 'correct',
            'root_apex': 'correct', 'surface_assessability': 'both', 'rbl_measurement': 'correct',
            'landmark_usability': 'yes',
        }
        pattern_indeterminate['teeth'][0]['annotation_provenance'] = 'expert_created'
        for surface in pattern_indeterminate['teeth'][0]['surfaces']:
            surface['annotation_provenance'] = 'expert_created'
            surface['finding'] = 'present'
            surface['pattern'] = 'indeterminate'
            surface['uncertainty_reasons'] = []
        pattern_indeterminate_saved = local.post(f"{url}/{pattern_indeterminate_case['case_id']}/reviews", headers=alpha,
                                                  json={'parent_id': None, 'decision': 'submitted', 'assessment': pattern_indeterminate})
        assert pattern_indeterminate_saved.status_code == 201, pattern_indeterminate_saved.text


def test_frozen_assignment_uses_exact_mgi_highest_grade_and_seeded_brar_sample():
    # The frontend derives this value when FDI identity is intentionally left blank.
    # It must remain a valid DenPAR response at submission time.
    from app.expert_validation import QUIZ_OPTIONS
    assert 'unable' in QUIZ_OPTIONS['denpar']['tooth_identity']

    frozen = local_expert_quiz.assignment_manifest()
    assert frozen['radiographic_core']['perio_kpt_cases'] == 18
    assert frozen['radiographic_core']['denpar_cases'] == 12
    assert frozen['brar']['seed'] == local_expert_quiz.BRAR_ASSIGNMENT_SEED
    assert len(frozen['brar']['selected']) == 15
    assert {row['published_level'] for row in frozen['brar']['selected']} == {1, 2, 3}
    assert frozen['gingivitis_mgi']['availability_by_highest_grade']['MGI0'] == 0
    assert frozen['gingivitis_mgi']['availability_by_highest_grade']['MGI1'] == 3
    source = {row['record_id']: row for row in local_expert_quiz._mgi_rows()}
    assert all(local_expert_quiz._highest_mgi(source[row['record_id']]) == int(row['highest_visible_mgi'][-1])
               for row in frozen['gingivitis_mgi']['selected'])
