"""Local name-based quiz over the frozen historical-pilot manifest."""
from datetime import datetime, timezone
from collections import Counter
import csv
import json
from pathlib import Path
import random
import threading
import uuid

from fastapi import HTTPException
from PIL import Image

from app import expert_validation_store as store
from app.review_foundation import _append_json

PROJECT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT / 'artifacts/historical-expert-pilot-v1/manifest.json'
BRAR_PUBLIC = PROJECT / 'artifacts/brar-review-pilot-v1/pilot_manifest.public.json'
BRAR_PRIVATE = PROJECT / 'artifacts/brar-review-pilot-v1/pilot_manifest.private.json'
MGI_MANIFEST = PROJECT / 'artifacts/gingivitis-image-level-split-v2/split_manifest.csv'
ASSIGNMENT_MANIFEST = PROJECT / 'artifacts/local-expert-quiz-v1/assignment_manifest.json'
SESSION_FREEZE = PROJECT / 'artifacts/local-expert-quiz-v1/session_freeze.json'
RECORDS = PROJECT / 'datasets/review/local_expert_quiz_v1'
STUDY_ID = 'local-historical-pilot-v1'
BRAR_ASSIGNMENT_SEED = 20261104
MGI_CASES_PER_HIGHEST_GRADE = 4
BRAR_MEASUREMENT_PROTOCOL = ('For BRAR, scan the full panoramic image and identify one radiographically worst assessable tooth surface. '
                             'Record the expert-measured bone loss at that site and calculate BRAR from that percentage and age. '
                             'This is an image-level comparison only: the current BRAR model does not produce per-tooth landmarks. '
                             'An optional second candidate site is an adjudication note only and is not a second measurement or scoring input.')
LOCK = threading.RLock()


def manifest():
    if not MANIFEST.is_file():
        raise HTTPException(503, 'Prepared validation assignment manifest is unavailable')
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if data.get('purpose') != 'historical_image_expert_reference_review':
        raise HTTPException(409, 'Validation assignment manifest purpose is invalid')
    return data


def _mgi_rows():
    if not MGI_MANIFEST.is_file():
        raise HTTPException(503, 'Prepared MGI validation assignment manifest is unavailable')
    with MGI_MANIFEST.open(encoding='utf-8-sig', newline='') as handle:
        return sorted((row for row in csv.DictReader(handle) if row['frozen_split'] == 'Test'),
                      key=lambda row: row['record_id'])


def _highest_mgi(row):
    return max((grade for grade in range(5) if int(row[f'MGI{grade}_regions']) > 0), default=None)


def prepare_assignment_manifest(destination=ASSIGNMENT_MANIFEST):
    """Freeze local-quiz MGI/BRAR selections before a reviewer starts work."""
    if destination.exists():
        raise FileExistsError(f'Assignment manifest already exists and is frozen: {destination}')
    if RECORDS.exists() and any(RECORDS.rglob('*.json')):
        raise RuntimeError('Cannot change the assignment manifest after local expert-review records exist')
    data = manifest()
    if not BRAR_PUBLIC.is_file() or not BRAR_PRIVATE.is_file():
        raise HTTPException(503, 'Prepared BRAR validation assignment manifest is unavailable')
    public = json.loads(BRAR_PUBLIC.read_text(encoding='utf-8'))
    private = json.loads(BRAR_PRIVATE.read_text(encoding='utf-8'))
    if public.get('published_labels_blinded') is not True or private.get('protocol_version') != '1.0':
        raise HTTPException(409, 'BRAR validation assignment manifest is invalid')
    brar_by_level = {level: sorted((row for row in private['entries'] if row['published_level'] == level),
                                   key=lambda row: row['pilot_case_id']) for level in (1, 2, 3)}
    if any(len(rows) < 5 for rows in brar_by_level.values()):
        raise HTTPException(409, 'BRAR validation assignment manifest lacks five cases for every published level')
    randomizer = random.Random(BRAR_ASSIGNMENT_SEED)
    brar_selected = []
    for level in (1, 2, 3):
        brar_selected.extend({'pilot_case_id': row['pilot_case_id'], 'published_level': level}
                             for row in randomizer.sample(brar_by_level[level], 5))

    mgi_by_highest = {grade: [row for row in _mgi_rows() if _highest_mgi(row) == grade] for grade in range(5)}
    mgi_selected = []
    for grade in range(5):
        # The frozen Test split currently has no highest-MGI0 cases and only three
        # highest-MGI1 cases. Preserve that shortfall rather than substituting a
        # lower/higher grade or using a non-Test image.
        for row in mgi_by_highest[grade][:MGI_CASES_PER_HIGHEST_GRADE]:
            mgi_selected.append({'record_id': row['record_id'], 'image_id': row['image_id'],
                                 'highest_visible_mgi': f'MGI{grade}'})

    payload = {
        'schema_version': 1,
        'purpose': 'local_expert_quiz_assignment',
        'radiographic_core': {
            'source_manifest': str(MANIFEST.relative_to(PROJECT)).replace('\\', '/'),
            'source_manifest_sha256': store.file_hash(MANIFEST),
            'perio_kpt_cases': sum(row['dataset_code'] == 'perio_kpt' for row in data['selected']),
            'denpar_cases': sum(row['dataset_code'] == 'denpar' for row in data['selected']),
            'selection_criteria': data['selection_criteria'],
        },
        'brar': {
            'source_public_manifest_sha256': store.file_hash(BRAR_PUBLIC),
            'source_private_manifest_sha256': store.file_hash(BRAR_PRIVATE),
            'seed': BRAR_ASSIGNMENT_SEED,
            'cases_per_published_level': 5,
            'selection_criteria': 'Seeded random sample of five blinded cases per published BRAR level from the prepared 45-case pilot manifest.',
            'selected': brar_selected,
        },
        'gingivitis_mgi': {
            'source_manifest_sha256': store.file_hash(MGI_MANIFEST),
            'frozen_split': 'Test',
            'cases_per_highest_grade_target': MGI_CASES_PER_HIGHEST_GRADE,
            'highest_grade_definition': 'The maximum MGI0-MGI4 region grade present in the image.',
            'availability_by_highest_grade': {f'MGI{grade}': len(rows) for grade, rows in mgi_by_highest.items()},
            'selection_criteria': 'Up to four Test images per exact highest visible MGI grade, ordered by frozen record ID. Shortfalls remain explicit and are not filled from another grade or split.',
            'selected': mgi_selected,
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return payload


def assignment_manifest():
    if not ASSIGNMENT_MANIFEST.is_file():
        raise HTTPException(503, 'Frozen local expert-quiz assignment manifest is unavailable')
    data = json.loads(ASSIGNMENT_MANIFEST.read_text(encoding='utf-8'))
    if data.get('purpose') != 'local_expert_quiz_assignment':
        raise HTTPException(409, 'Frozen local expert-quiz assignment manifest is invalid')
    expected = data.get('radiographic_core', {}).get('source_manifest_sha256')
    if expected != store.file_hash(MANIFEST):
        raise HTTPException(409, 'Radiographic assignment source manifest changed after local-quiz selection')
    if data.get('brar', {}).get('source_public_manifest_sha256') != store.file_hash(BRAR_PUBLIC) or data.get('brar', {}).get('source_private_manifest_sha256') != store.file_hash(BRAR_PRIVATE):
        raise HTTPException(409, 'BRAR assignment source manifest changed after local-quiz selection')
    if data.get('gingivitis_mgi', {}).get('source_manifest_sha256') != store.file_hash(MGI_MANIFEST):
        raise HTTPException(409, 'MGI assignment source manifest changed after local-quiz selection')
    return data


def session_freeze():
    if not SESSION_FREEZE.is_file():
        raise HTTPException(503, 'Local expert-quiz session freeze is unavailable')
    data = json.loads(SESSION_FREEZE.read_text(encoding='utf-8'))
    if data.get('purpose') != 'local_expert_quiz_session_freeze':
        raise HTTPException(409, 'Local expert-quiz session freeze is invalid')
    if data.get('assignment_manifest_sha256') != store.file_hash(ASSIGNMENT_MANIFEST):
        raise HTTPException(409, 'Frozen local assignment manifest changed after the session freeze')
    return data


def assignments():
    """Return only the selections frozen in the local expert-quiz manifest."""
    rows = list(manifest()['selected'])
    frozen = assignment_manifest()
    if not BRAR_PUBLIC.is_file() or not BRAR_PRIVATE.is_file():
        raise HTTPException(503, 'Prepared BRAR validation assignment manifest is unavailable')
    public = json.loads(BRAR_PUBLIC.read_text(encoding='utf-8'))
    private = json.loads(BRAR_PRIVATE.read_text(encoding='utf-8'))
    if public.get('published_labels_blinded') is not True or private.get('protocol_version') != '1.0':
        raise HTTPException(409, 'BRAR validation assignment manifest is invalid')
    visible = {row['pilot_case_id']: row for row in public['entries']}
    private_by_case = {row['pilot_case_id']: row for row in private['entries']}
    brar_selected = frozen.get('brar', {}).get('selected', [])
    if len(brar_selected) != 15 or Counter(row.get('published_level') for row in brar_selected) != Counter({1: 5, 2: 5, 3: 5}):
        raise HTTPException(409, 'Frozen BRAR assignment must contain five cases per published level')
    for chosen in brar_selected:
        secret = private_by_case.get(chosen.get('pilot_case_id'))
        if not secret or secret['published_level'] != chosen.get('published_level'):
            raise HTTPException(409, 'Frozen BRAR assignment does not match its private source manifest')
        safe = visible[secret['pilot_case_id']]
        rows.append({'pilot_case_id': safe['pilot_case_id'], 'dataset_code': 'brar',
                     'source_image_code': safe['pilot_case_id'], 'source_path': secret['image_reference'],
                     'source_sha256': safe['sha256'], 'age_years': safe['age'],
                     'eligibility': 'eligible',
                      'selection_criteria': f"Seeded random BRAR selection (seed {frozen['brar']['seed']}); five blinded cases per published level"})
    mgi_by_record = {row['record_id']: row for row in _mgi_rows()}
    mgi_selected = frozen.get('gingivitis_mgi', {}).get('selected', [])
    if len({row.get('record_id') for row in mgi_selected}) != len(mgi_selected):
        raise HTTPException(409, 'Frozen MGI assignment contains duplicate records')
    for chosen in mgi_selected:
        row = mgi_by_record.get(chosen.get('record_id'))
        label = chosen.get('highest_visible_mgi')
        expected_grade = int(label[3:]) if isinstance(label, str) and label in {f'MGI{grade}' for grade in range(5)} else None
        if not row or _highest_mgi(row) != expected_grade:
            raise HTTPException(409, 'Frozen MGI assignment does not match an exact highest-grade Test image')
        source = ('datasets/sources/gingivitis_image_captioning/'
                  'A DENTAL INTRAORAL IMAGE DATASET OF GINGIVITIS FOR IMAGE CAPTIONING/'
                  f"Dataset/Dataset/{row['original_split']}/Images/{row['image_id']}.jpg")
        rows.append({'pilot_case_id': 'MGI-' + row['image_id'], 'dataset_code': 'gingivitis_mgi',
                     'source_image_code': 'MGI-' + row['image_id'], 'source_path': source,
                     'source_sha256': row['image_sha256'], 'eligibility': 'eligible',
                     'selection_criteria': 'Frozen Test image with exact highest visible MGI grade; shortfalls were not substituted from another grade or split'})
    return rows


def study():
    freeze = session_freeze()
    data = manifest()
    return {'study_id': STUDY_ID, 'title': 'Historical expert dataset validation',
            'purpose': data['purpose'], 'reviewers': [], 'adjudicators': [],
            'model': 'maskrcnn_perio_kpt', 'patient_independence': 'UNVERIFIED',
            'protocol': {'version': data['protocol_version'],
                          'instructions': 'Independently assess each assigned radiograph and record only visible, supportable structures. Do not infer diagnosis, staging, treatment, or progression. ' + BRAR_MEASUREMENT_PROTOCOL,
                         'severity_categories': [], 'severity_definition': '',
                         'approved_by': 'NOT AVAILABLE',
                         'approval_reference': 'Prepared historical pilot; formal protocol approval reference NOT RECORDED',
                         'reference_reviewer': 'NOT AVAILABLE',
                          'require_adjudication_before_scoring': True,
                          'assignment_manifest_sha256': freeze['assignment_manifest_sha256'],
                          'assigned_image_count': freeze['assigned_image_count']}}


def assignment(case_id):
    row = next((item for item in assignments() if item['pilot_case_id'] == case_id), None)
    if not row:
        raise HTTPException(404, 'Image is not in the frozen local validation assignment')
    return row


def image_path(row):
    path = (PROJECT / row['source_path']).resolve()
    if not path.is_relative_to(PROJECT.resolve()) or not path.is_file():
        raise HTTPException(409, 'Assigned source image is missing')
    if store.file_hash(path) != row['source_sha256']:
        raise HTTPException(409, 'Assigned source image hash changed')
    return path


def session_id(user):
    session_freeze()
    fingerprint = store.file_hash(ASSIGNMENT_MANIFEST)
    return 'session-' + store.digest((user['code'] + ':' + fingerprint).encode())[:24]


def history(user, case_id):
    folder = RECORDS / store.safe(session_id(user)) / store.safe(case_id)
    return sorted([json.loads(path.read_text(encoding='utf-8')) for path in folder.glob('*.json')],
                  key=lambda row: (row['created_at'], row['record_id']))


def cases(user):
    rows = []
    for assigned in assignments():
        path = image_path(assigned)
        with Image.open(path) as probe:
            width, height = probe.size
        records = history(user, assigned['pilot_case_id']); latest = records[-1] if records else None
        submitted = next((row for row in reversed(records) if row['decision'] == 'submitted'), None)
        rows.append({'case_id': assigned['pilot_case_id'], 'width': width, 'height': height,
                     'dataset_category': assigned['dataset_code'], 'eligibility': assigned['eligibility'],
                     'age_years': assigned.get('age_years'),
                     'exclusion_reason': '', 'evaluation_exclusions': [], 'can_compare': False,
                     'review_locked': False, 'status': 'completed' if submitted else 'in_review' if latest else 'pending',
                     'own_latest': latest, 'own_history': records})
    return rows


def save(user, case_id, payload):
    assigned = assignment(case_id); image_path(assigned)
    with LOCK:
        records = history(user, case_id); previous = records[-1] if records else None
        if payload.parent_id != (previous['record_id'] if previous else None):
            raise HTTPException(409, 'A newer saved version exists. Reload this image before saving again.')
        if any(row['decision'] == 'submitted' for row in records) and not payload.revision_reason.strip():
            raise HTTPException(422, 'Explain why a submitted review is being revised')
        record = {**payload.model_dump(), 'schema_version': 2, 'record_id': uuid.uuid4().hex,
                  'study_id': STUDY_ID, 'session_id': session_id(user), 'case_id': case_id,
                  'dataset_category': assigned['dataset_code'], 'source_image_code': assigned['source_image_code'],
                  'source_sha256': assigned['source_sha256'], 'created_by': user['code'],
                  'expert_name': user.get('display_name', user['code']),
                  'identity_status': 'VERIFIED' if user.get('qualified') else 'SELF-REPORTED / UNVERIFIED',
                  'created_at': datetime.now(timezone.utc).isoformat(), 'version': len(records) + 1,
                  'blind': True, 'historical_image_review': True,
                  'patient_independence': 'UNVERIFIED', 'clinical_validation': False}
        if assigned['dataset_code'] == 'brar':
            record['brar_measurement_protocol'] = BRAR_MEASUREMENT_PROTOCOL
        _append_json(RECORDS / session_id(user) / case_id / (record['record_id'] + '.json'), record)
        return record


def annotation_audit(user):
    """Descriptive coverage of this expert's latest submitted annotations only."""
    finding = Counter(); pattern = Counter(); provenance = Counter(); mgi = Counter(); brar = Counter()
    total_teeth = total_surfaces = missing_surfaces = rbl_available = rbl_missing = 0
    submitted_images = unassessable_images = 0
    for assigned in assignments():
        records = history(user, assigned['pilot_case_id'])
        review = next((row for row in reversed(records) if row['decision'] == 'submitted'), None)
        if not review:
            continue
        submitted_images += 1
        assessment = review['assessment']
        if assessment['assessability'] == 'not_assessable':
            unassessable_images += 1
        category = assigned['dataset_code']
        if category == 'gingivitis_mgi':
            label = assessment.get('quiz_answers', {}).get('highest_visible_mgi')
            mgi[label or 'missing'] += 1
            continue
        if category == 'brar':
            label = assessment.get('quiz_answers', {}).get('reviewer_level')
            brar['Level ' + label if label else 'missing'] += 1
        for tooth in assessment['teeth']:
            total_teeth += 1
            by_side = {surface['surface']: surface for surface in tooth['surfaces']}
            missing_surfaces += len({'mesial', 'distal'} - set(by_side))
            for surface in by_side.values():
                total_surfaces += 1
                state = surface['finding']
                finding['indeterminate' if state == 'uncertain' else state] += 1
                pattern[surface['pattern']] += 1
                provenance[surface.get('annotation_provenance', 'not_recorded')] += 1
                if surface.get('rbl_percent') is None:
                    rbl_missing += 1
                else:
                    rbl_available += 1
    unreviewed = len(assignments()) - submitted_images
    return {
        'schema_version': 1, 'generated_at': datetime.now(timezone.utc).isoformat(),
        'scope': 'Latest submitted records for the current expert only; original labels and model outputs excluded',
        'expert_name': user.get('display_name', user['code']), 'session_id': session_id(user),
        'images': {'assigned': len(assignments()), 'submitted': submitted_images,
                   'unassessable': unassessable_images, 'unreviewed': unreviewed},
        'localized_radiographic_bone_loss': {
            'expert_labeled_examples': total_surfaces,
            'positive': finding['present'], 'negative': finding['absent'],
            'indeterminate': finding['indeterminate'], 'not_assessable': finding['not_assessable'],
            'missing_labels': missing_surfaces,
            'expert_created': provenance['expert_created'],
            'expert_corrected': provenance['expert_corrected'],
            'existing_annotation_accepted': provenance['existing_annotation_accepted']},
        'bone_loss_pattern': {'expert_labeled_examples': total_surfaces, 'horizontal': pattern['horizontal'],
                              'angular_vertical': pattern['angular'], 'indeterminate': pattern['indeterminate'],
                              'not_assessable': pattern['not_assessable'], 'missing_labels': missing_surfaces},
        'derived_rbl': {'available': rbl_available, 'missing_or_invalid_landmarks': rbl_missing,
                        'unit': 'percent; derived from visible CEJ, crest, and linked root apex'},
        'mgi_image_level': {**{f'MGI{i}': mgi[f'MGI{i}'] for i in range(5)}, 'missing_labels': mgi['missing']},
        'brar_image_level': {**{f'Level {i}': brar[f'Level {i}'] for i in range(1, 4)}, 'missing_labels': brar['missing']},
        'severity': {'supported': False, 'reason': 'The local protocol does not define approved severity thresholds'},
        'limitations': [
            'Counts are descriptive and do not establish adequate class representation.',
            'Unreviewed images have unknown tooth/surface counts and are not converted to negative examples.',
            'Missing or unassessable labels are never counted as absent.',
            'These records are not automatically used for training or model evaluation.'
        ]}
