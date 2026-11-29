"""Run five clearly synthetic local-quiz submissions, then archive their records.

This checks the technical save path only. It intentionally does not estimate a
dentist's review time or create clinical annotations.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from time import perf_counter

from PIL import Image

from app import expert_validation as api
from app import local_expert_quiz
from app.expert_validation_schema import ReviewInput


TEST_NAME = 'Pre-session technical dry run 2026-11-04'
ARCHIVE_ROOT = Path(__file__).resolve().parents[1] / 'artifacts/local-expert-quiz-v1/dry-runs'


def assessment_for(category):
    return {
        'quality': 'unusable',
        'assessability': 'not_assessable',
        'uncertainty_reasons': ['Technical dry run only; no clinical assessment was performed.'],
        'comments': 'Synthetic pre-session technical dry run. Do not use as clinical data, reference labels, or timing evidence.',
        'teeth': [],
        'cej_rule_confirmed': False,
        'quiz_answers': {'segmentation_suitability': 'exclude'} if category == 'denpar' else {},
    }


def main():
    user = {'code': 'technical-dry-run-20261104', 'display_name': TEST_NAME, 'qualified': False}
    assigned = local_expert_quiz.assignments()
    chosen = []
    for category in ('perio_kpt', 'denpar', 'brar', 'gingivitis_mgi'):
        chosen.append(next(row for row in assigned if row['dataset_code'] == category))
    chosen.append(next(row for row in assigned if row['dataset_code'] == 'perio_kpt' and row['pilot_case_id'] != chosen[0]['pilot_case_id']))
    session_folder = local_expert_quiz.RECORDS / local_expert_quiz.store.safe(local_expert_quiz.session_id(user))
    if session_folder.exists():
        raise RuntimeError(f'Dry-run session already exists: {session_folder}')

    started = perf_counter()
    for row in chosen:
        with Image.open(local_expert_quiz.image_path(row)) as probe:
            width, height = probe.size
        value = local_expert_quiz.study()
        check_row = {**row, 'width': width, 'height': height, 'has_prior_review': False,
                     'existing_annotation_available': False}
        payload = ReviewInput(parent_id=None, decision='submitted', assessment=assessment_for(row['dataset_code']))
        api.check_assessment(payload.assessment, value, check_row, True)
        api.check_quiz(payload.assessment, check_row, True)
        local_expert_quiz.save(user, row['pilot_case_id'], payload)
    elapsed = perf_counter() - started

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    archive = ARCHIVE_ROOT / f'{stamp}-technical-dry-run'
    archive.mkdir(parents=True, exist_ok=False)
    shutil.move(str(session_folder), str(archive / 'records'))
    report = {
        'schema_version': 1,
        'test_name': TEST_NAME,
        'executed_at': datetime.now(timezone.utc).isoformat(),
        'case_count': len(chosen),
        'case_ids_by_category': [{'case_id': row['pilot_case_id'], 'dataset_category': row['dataset_code']} for row in chosen],
        'technical_elapsed_seconds': elapsed,
        'human_review_time_estimate': 'NOT AVAILABLE: automated technical submissions are not a dentist workflow-time measurement.',
        'records_archived_from': str(session_folder),
        'records_archive': str(archive / 'records'),
        'clinical_data_created': False,
    }
    (archive / 'technical_dry_run.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
