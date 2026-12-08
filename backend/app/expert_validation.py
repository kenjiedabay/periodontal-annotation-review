"""Authenticated study workflow, isolated from legacy blind-first records."""
import io
import json
import math
import re
import uuid
import zipfile

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, Response

from app import expert_validation_store as store
from app.expert_validation_schema import (StudyInput, CaseInput, ReviewInput, Assessment,
    AdjudicationInput, MatchingInput, DiscrepancyInput, Questionnaire, EligibilityInput, CalibrationInput,
    ExpertNameInput)
from app import tooth_segmentation as tooth
from app import local_expert_quiz
from app.preprocessing.config import load_config

router = APIRouter(prefix='/api/expert-validation', tags=['expert validation studies'])


def checkpoints(model):
    paths = {'maskrcnn': tooth.CHECKPOINT}
    if model == 'maskrcnn_perio_kpt':
        from app import perio_kpt_connected_inference as perio
        paths.update(perio_kpt=perio.CHECKPOINT)
        if perio.RBL_CHECKPOINT.is_file() and perio.RBL_CALIBRATION.is_file():
            paths.update(experimental_rbl=perio.RBL_CHECKPOINT, rbl_calibration=perio.RBL_CALIBRATION)
    return paths


def identities(model):
    result = {}
    for key, path in checkpoints(model).items():
        if not path.is_file():
            raise HTTPException(409, f'{key} checkpoint unavailable; choose an available model before freezing a study')
        result[key] = {'identifier': path.name, 'sha256': store.file_hash(path)}
    return result


@router.get('/local-accounts')
def local_accounts(request: Request):
    store.local_request(request)
    return [{k: v for k, v in account.items() if k != 'token_sha256'} for account in store.accounts()]


@router.post('/name-session')
def name_session(payload: ExpertNameInput, request: Request):
    store.local_request(request)
    account = store.self_register_reviewer(payload.name)
    return {'reviewer_code': account['code'], 'display_name': account['display_name'],
            'identity_status': 'VERIFIED' if account.get('qualified') else 'SELF-REPORTED / UNVERIFIED'}


@router.get('/session')
def session(user=Depends(store.actor)):
    return user


@router.get('/studies')
def studies(user=Depends(store.actor)):
    if user.get('self_registered'):
        return [local_expert_quiz.study()]
    # Remote bearer authentication changes access, not the frozen assignment
    # or the append-only local storage used by the expert quiz.
    result = [local_expert_quiz.study()] if user.get('expert_quiz') else []
    for path in store.ROOT.glob('study-*/study.json'):
        value = store.study(path.parent.name)
        if 'researcher' in user['roles'] or user.get('self_registered') or user['code'] in value['reviewers'] + value['adjudicators']:
            result.append(value)
    return result


@router.get('/accounts')
def accounts(user=Depends(store.actor)):
    store.require(user, 'researcher')
    return [{k: v for k, v in row.items() if k != 'token_sha256'} for row in store.accounts()]


@router.post('/studies', status_code=201)
def create_study(payload: StudyInput, user=Depends(store.actor)):
    store.require(user, 'researcher')
    available = {a['code']: a for a in store.accounts()}
    if payload.protocol.require_adjudication_before_scoring and not payload.adjudicators:
        raise HTTPException(422, 'Required adjudication needs an assigned qualified adjudicator')
    if len(set(payload.reviewers)) != len(payload.reviewers) or len(set(payload.adjudicators)) != len(payload.adjudicators):
        raise HTTPException(422, 'Reviewer and adjudicator assignments must be unique')
    for role, codes in [('reviewer', payload.reviewers), ('adjudicator', payload.adjudicators)]:
        if any(c not in available or role not in available[c]['roles'] or not available[c].get('qualified') for c in codes):
            raise HTTPException(422, f'Every {role} must have an operator-verified qualified account')
    if any('researcher' in available[c]['roles'] for c in payload.reviewers):
        raise HTTPException(422, 'Blinded reviewer accounts must be separate from researcher accounts')
    if payload.protocol.reference_reviewer not in payload.reviewers or payload.protocol.approved_by not in available or not available[payload.protocol.approved_by].get('qualified'):
        raise HTTPException(422, 'Protocol needs a qualified approver and an assigned primary reference reviewer')
    value = {**payload.model_dump(), 'study_id': 'study-' + uuid.uuid4().hex, 'schema_version': 1,
             'study_version': 1, 'created_at': store.now(), 'created_by': user['code'],
             'checkpoint_identities': identities(payload.model), 'inference_configuration': load_config().as_dict(),
             'patient_independence': 'UNVERIFIED', 'clinical_validation': False}
    with store.transaction():
        store._append_json(store.folder(value['study_id']) / 'study.json', value)
    return value


def public_case(value, row, user):
    reviews = [r for r in store.events(value['study_id'], 'review', row['case_id']) if r['created_by'] == user['code']]
    latest = reviews[-1] if reviews else None
    excluded = store.eligibility(value, row)
    status = 'excluded' if row['eligibility'] == 'excluded' else 'unresolved' if excluded else 'completed' if store.ready(value['study_id'], row['case_id']) else 'in_review' if store.events(value['study_id'], 'review', row['case_id']) else 'pending'
    result = {k: row[k] for k in ('case_id', 'width', 'height', 'eligibility', 'exclusion_reason')}
    result['dataset_category'] = store.category(row)
    result['review_locked'] = bool(store.events(value['study_id'], 'release', row['case_id']))
    result.update(status=status, can_compare=store.ready(value['study_id'], row['case_id']), own_latest=latest,
                  own_history=reviews, evaluation_exclusions=excluded)
    if status == 'completed':
        from app.expert_validation_report import expert_disagreements
        disputes = {r['discrepancy_id']: r for r in store.events(value['study_id'], 'discrepancy', row['case_id'])}
        ref = store.reference(value['study_id'], row['case_id'])
        if value['protocol'].get('require_adjudication_before_scoring') and ref['kind'] != 'adjudication':
            result['status'] = 'awaiting_adjudication'
        uncertain = any(s['finding'] in {'uncertain', 'not_assessable'} for t in ref['assessment']['teeth'] for s in t['surfaces'])
        if uncertain or any(r['status'] == 'unresolved' for r in disputes.values()) or (expert_disagreements(value['study_id'], row['case_id']) and ref['kind'] != 'adjudication'):
            result['status'] = 'unresolved'
    if 'researcher' in user['roles']:
        result['manifest'] = row
        result['calibration'] = store.latest(value['study_id'], 'calibration', row['case_id'])
    return result


@router.get('/studies/{study_id}/cases')
def cases(study_id: str, user=Depends(store.actor)):
    if study_id == local_expert_quiz.STUDY_ID:
        if not user.get('expert_quiz'):
            raise HTTPException(403, 'Local expert review identity required')
        return local_expert_quiz.cases(user)
    if user.get('self_registered'):
        raise HTTPException(403, 'Self-reported reviewers are limited to the local validation assignment')
    value = store.access(study_id, user)
    return [public_case(value, row, user) for row in store.case_rows(study_id)]


@router.get('/studies/{study_id}/annotation-audit')
def annotation_audit(study_id: str, user=Depends(store.actor)):
    if study_id != local_expert_quiz.STUDY_ID or not user.get('expert_quiz'):
        raise HTTPException(403, 'The local annotation audit is available only to the current expert session')
    return local_expert_quiz.annotation_audit(user)


@router.get('/studies/{study_id}/progress')
def study_progress(study_id: str, user=Depends(store.actor)):
    from app.expert_validation_progress import progress
    with store.transaction():
        return progress(study_id, user)


@router.post('/studies/{study_id}/cases/{case_id}/eligibility', status_code=201)
def set_eligibility(study_id: str, case_id: str, payload: EligibilityInput, user=Depends(store.actor)):
    store.require(user, 'researcher'); store.access(study_id, user); store.case(study_id, case_id)
    with store.transaction():
        store.parent_check(payload.parent_id, store.latest(study_id, 'eligibility', case_id))
        return store.append(study_id, 'eligibility', user, {**payload.model_dump(), 'changes_source_provenance': False}, case_id)


@router.post('/studies/{study_id}/cases/{case_id}/calibration', status_code=201)
def set_calibration(study_id: str, case_id: str, payload: CalibrationInput, user=Depends(store.actor)):
    store.require(user, 'researcher'); store.access(study_id, user); store.case(study_id, case_id)
    if not any(a['code'] == payload.verified_by and a.get('qualified') for a in store.accounts()):
        raise HTTPException(422, 'Calibration requires a qualified verifier and a source reference')
    with store.transaction():
        store.parent_check(payload.parent_id, store.latest(study_id, 'calibration', case_id))
        return store.append(study_id, 'calibration', user, payload.model_dump(), case_id)


@router.post('/studies/{study_id}/cases', status_code=201)
async def add_case(study_id: str, metadata: str = Form(...), image: UploadFile = File(...), user=Depends(store.actor)):
    store.require(user, 'researcher'); value = store.access(study_id, user)
    try:
        payload = CaseInput.model_validate_json(metadata)
    except ValueError as error:
        raise HTTPException(422, 'Invalid case metadata: ' + str(error)) from error
    if not payload.privacy_checked:
        raise HTTPException(422, 'An authorized operator must check metadata and burned-in identifiers before import')
    if value['purpose'] == 'historical_image_expert_reference_review' and not all(
            x.strip() for x in (payload.original_partition, payload.known_exposure_history, payload.selection_criteria)):
        raise HTTPException(422, 'Historical review requires original partition, exposure history and selection criteria')
    if payload.split == 'Testing' and value['purpose'] != 'historical_image_expert_reference_review':
        raise HTTPException(422, 'Historical Testing cannot enter a validation study')
    if payload.eligibility != 'eligible' and not payload.exclusion_reason.strip():
        raise HTTPException(422, 'Explain exclusion or unresolved eligibility')
    if value['purpose'] == 'independent_final' and (payload.split != 'independent_holdout' or not payload.never_used_for_development):
        raise HTTPException(422, 'Final evaluation requires an independently held-out source and an exposure audit attestation')
    raw = await image.read(30*1024*1024+1)
    if len(raw) > 30*1024*1024:
        raise HTTPException(413, 'Image exceeds 30 MB')
    # Decode only raster radiographs; no original filenames or EXIF enter storage.
    from PIL import Image
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            if probe.format not in {'PNG', 'JPEG'} or probe.width*probe.height > 25_000_000:
                raise ValueError('Use PNG or JPEG up to 25 megapixels')
            if probe.mode not in {'L', 'RGB'}:
                raise ValueError('Use an 8-bit grayscale or RGB radiograph')
            probe.verify()
    except Exception as error:
        raise HTTPException(422, 'Invalid radiograph: use 8-bit PNG/JPEG up to 25 megapixels') from error
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise HTTPException(422, 'Image cannot be decoded')
    px = store.pixel_hash(decoded)
    # Historical expert-reference studies retain the operator-supplied exposure
    # history but do not require the expensive local exact-match screen used by
    # independent-final imports. Final studies remain fail-closed below.
    screen = ({'hashes': set(), 'complete': False, 'known_pixel_match': None, 'scanned': 0,
               'unreadable': 0,
               'scope': 'Historical study; exposure history supplied by operator; exact local screen not required.'}
              if value['purpose'] == 'historical_image_expert_reference_review'
              else store.exposure_index())
    exposure = {k: v for k, v in screen.items() if k != 'hashes'}
    exposure['known_pixel_match'] = px in screen['hashes']
    if value['purpose'] == 'independent_final' and (not exposure['complete'] or exposure['known_pixel_match']):
        raise HTTPException(422, 'Final-evaluation exposure screen incomplete or image matches a known development source')
    encoded = cv2.imencode('.png', decoded)[1].tobytes()
    case_id = 'case-' + uuid.uuid4().hex
    with store.transaction():
        existing = store.other_cases()
        if any(r['pixel_sha256'] == px for r in existing):
            raise HTTPException(409, 'Duplicate image already registered in a study')
        if any(r['study_id'] == study_id and (r['dataset_code'], r['source_image_code']) == (payload.dataset_code, payload.source_image_code) for r in existing):
            raise HTTPException(409, 'Duplicate source identifier')
        if value['purpose'] == 'independent_final' and payload.patient_group and any(r['patient_group'] == payload.patient_group and r['split'] != 'independent_holdout' for r in existing):
            raise HTTPException(422, 'Possible patient overlap with development data')
        path = store.folder(study_id) / 'images' / (case_id + '.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(encoded)
        row = store.append(study_id, 'case', user, {**payload.model_dump(), 'source_sha256': store.digest(raw),
            'pixel_sha256': px, 'stored_sha256': store.digest(encoded), 'width': decoded.shape[1], 'height': decoded.shape[0],
            'exposure_screen': exposure, 'patient_independence': 'UNVERIFIED'}, case_id)
    return public_case(value, row, user)


@router.get('/studies/{study_id}/cases/{case_id}/image')
def image(study_id: str, case_id: str, user=Depends(store.actor)):
    if study_id == local_expert_quiz.STUDY_ID:
        if not user.get('expert_quiz'):
            raise HTTPException(403, 'Local expert review identity required')
        return FileResponse(local_expert_quiz.image_path(local_expert_quiz.assignment(case_id)), headers={'Cache-Control': 'no-store'})
    if user.get('self_registered'):
        raise HTTPException(403, 'Self-reported reviewers are limited to the local validation assignment')
    store.access(study_id, user)
    row = store.case(study_id, case_id)
    return FileResponse(store.image_path(study_id, row), media_type='image/png', headers={'Cache-Control': 'no-store'})


QUIZ_OPTIONS = {
    'perio_kpt': {
        'tooth_identity': {'correct', 'incorrect', 'unable', 'not_applicable'},
        'cej_landmark': {'correct', 'incorrect', 'not_visible', 'uncertain'},
        'crest_landmark': {'correct', 'incorrect', 'not_visible', 'uncertain'},
        'root_apex': {'correct', 'incorrect', 'not_visible', 'uncertain'},
        'surface_assessability': {'both', 'mesial_only', 'distal_only', 'neither'},
        'rbl_measurement': {'correct', 'incorrect', 'not_measurable', 'uncertain'},
        'landmark_usability': {'yes', 'no', 'uncertain'},
    },
    'denpar': {
        'tooth_identity': {'correct', 'incorrect', 'unable', 'uncertain'},
        'tooth_boundary': {'correct', 'incorrect', 'uncertain', 'not_assessable'},
        'tooth_visibility': {'fully_visible', 'partially_cropped', 'severely_cropped', 'uncertain'},
        'adjacent_separation': {'correct', 'incorrect', 'uncertain'},
        'segmentation_suitability': {'accept', 'correct_resubmit', 'exclude'},
    },
    'brar': {
        'maximum_loss_surface': {'mesial', 'distal'},
        'reviewer_level': {'1', '2', '3'},
    },
    'gingivitis_mgi': {
        'highest_visible_mgi': {'MGI0', 'MGI1', 'MGI2', 'MGI3', 'MGI4'},
        'inflammation_distribution': {'localized', 'generalized', 'indeterminate'},
        'assessment_confidence': {'high', 'moderate', 'low'},
    },
}


def check_quiz(assessment, row, submitting):
    if not submitting:
        return
    # The simplified periapical workflow intentionally collects only tooth
    # selection and CEJ/crest/apex landmarks; it does not use the disease or
    # surface-assessment questionnaire.
    if assessment.quiz_answers.get('evaluation_mode') in {'landmark_only', 'model_output_only'}:
        return
    category = store.category(row)
    rules = QUIZ_OPTIONS.get(category)
    if not rules:
        raise HTTPException(422, 'This dataset does not have an approved validation quiz')
    if assessment.assessability == 'not_assessable':
        required = {'segmentation_suitability'} if category == 'denpar' else set()
    else:
        required = set(rules)
    missing = sorted(key for key in required if assessment.quiz_answers.get(key) not in rules[key])
    # ``second_candidate_note`` is optional BRAR adjudication context only. It is
    # retained with the review but is not a measurement or scoring input.
    free_text = {'maximum_loss_fdi', 'bone_loss_percent', 'reviewer_brar', 'second_candidate_note'} if category == 'brar' else set()
    invalid = sorted(key for key, value in assessment.quiz_answers.items()
                     if key not in free_text and (key not in rules or value not in rules[key]))
    if missing or invalid:
        raise HTTPException(422, 'Complete the required dataset questions with approved answers')
    if category == 'denpar' and assessment.quiz_answers.get('segmentation_suitability') == 'exclude' and not assessment.uncertainty_reasons:
        raise HTTPException(422, 'Explain why this annotation should be excluded')
    if category == 'denpar' and assessment.quiz_answers.get('tooth_boundary') == 'incorrect' and not any(len(t.mask_polygon) >= 3 for t in assessment.teeth):
        raise HTTPException(422, 'Draw a corrected tooth boundary before submitting')
    if category == 'perio_kpt':
        marks = [mark for tooth in assessment.teeth for mark in ([root.apex for root in tooth.roots] + [item for surface in tooth.surfaces for item in (surface.cej, surface.crest)])]
        if any(assessment.quiz_answers.get(key) == 'incorrect' for key in ('cej_landmark', 'crest_landmark', 'root_apex')) and not any(mark.point for mark in marks):
            raise HTTPException(422, 'Place the corrected visible landmark before submitting')
    if category == 'brar' and assessment.assessability != 'not_assessable':
        answers = assessment.quiz_answers
        try:
            fdi = answers['maximum_loss_fdi']
            loss = float(answers['bone_loss_percent'])
            brar = float(answers['reviewer_brar'])
        except (KeyError, TypeError, ValueError):
            raise HTTPException(422, 'Complete the BRAR tooth, bone-loss percentage, and BRAR value')
        if fdi not in {f'{q}{t}' for q in range(1, 5) for t in range(1, 9)}:
            raise HTTPException(422, 'Enter a valid FDI tooth for maximum bone loss')
        if not 0 <= loss <= 100 or brar < 0:
            raise HTTPException(422, 'BRAR measurements are outside the approved range')
        age = row.get('age_years')
        if not age or abs(brar - (loss / age)) > 0.02:
            raise HTTPException(422, 'BRAR must equal bone-loss percentage divided by age')
        expected_level = '1' if brar < .25 else '2' if brar <= 1 else '3'
        if answers.get('reviewer_level') != expected_level:
            raise HTTPException(422, 'Expert BRAR level does not match the recorded BRAR value')
        cej = [surface.cej.point for tooth in assessment.teeth for surface in tooth.surfaces if surface.cej.point]
        crest = [surface.crest.point for tooth in assessment.teeth for surface in tooth.surfaces if surface.crest.point]
        apex = [root.apex.point for tooth in assessment.teeth for root in tooth.roots if root.apex.point]
        if not cej or not crest or not apex:
            raise HTTPException(422, 'Place the CEJ, crest, and apex landmarks for the maximum-loss site')


def check_assessment(assessment: Assessment, value, row, submitting=True):
    # The periapical expert landmark workflow records CEJ, crest, and apex only.
    # Its schema still carries mesial/distal surface placeholders for compatibility,
    # but those placeholders are not disease findings and must not require a reason.
    landmark_only = assessment.quiz_answers.get('evaluation_mode') in {'landmark_only', 'model_output_only'}
    category = store.category(row)
    if submitting and category != 'gingivitis_mgi' and assessment.assessability != 'not_assessable' and not assessment.cej_rule_confirmed:
        raise HTTPException(422, 'Confirm that restorations/crown margins are not substituted for CEJ')
    if submitting and not landmark_only and category != 'gingivitis_mgi' and assessment.assessability != 'not_assessable' and not assessment.teeth:
        raise HTTPException(422, 'Record a tooth assessment, or mark the image not assessable with a reason')
    for t in assessment.teeth:
        if submitting and not t.surfaces:
            raise HTTPException(422, 'Record mesial/distal assessments for each included tooth')
        marks = [r.apex for r in t.roots] + [m for s in t.surfaces for m in (s.cej, s.crest)]
        points = [m.point for m in marks if m.point] + t.mask_polygon
        if any(not (0 <= x < row['width'] and 0 <= y < row['height']) for x, y in points):
            raise HTTPException(422, 'Coordinates must use original-image pixels within the image')
        for s in t.surfaces:
            if s.severity not in value['protocol']['severity_categories'] + ['uncertain', 'indeterminate', 'not_assessable']:
                raise HTTPException(422, 'Severity must follow the frozen expert-approved protocol')
            if submitting and value.get('study_id') == local_expert_quiz.STUDY_ID and value['protocol']['severity_categories'] and s.severity == 'uncertain':
                raise HTTPException(422, 'Choose a protocol severity, indeterminate, or not assessable explicitly')
            # A definite finding with an indeterminate pattern is still a valid
            # annotation.  Notes remain optional in that case; require an
            # explanation only when the finding itself cannot be assessed.
            if submitting and not landmark_only and s.finding in {'uncertain', 'indeterminate', 'not_assessable'} and not any(r.strip() for r in s.uncertainty_reasons):
                raise HTTPException(422, 'Document uncertain or unassessable surface findings')
            roots = {root.root_id: root.apex for root in t.roots}
            apex = roots.get(s.root_id) if s.root_id else None
            if s.cej.point and s.crest.point and apex and apex.point:
                root_length = math.dist(s.cej.point, apex.point)
                s.rbl_percent = 100 * math.dist(s.cej.point, s.crest.point) / root_length if root_length else None
            else:
                s.rbl_percent = None
    if submitting and value.get('study_id') == local_expert_quiz.STUDY_ID and category in {'perio_kpt', 'denpar', 'brar'} and assessment.assessability != 'not_assessable':
        for tooth in assessment.teeth:
            if tooth.fdi and not re.fullmatch(r'[1-4][1-8]', tooth.fdi):
                raise HTTPException(422, 'Enter a valid FDI tooth number or leave it blank when identity cannot be determined')
            if {surface.surface for surface in tooth.surfaces} != {'mesial', 'distal'}:
                raise HTTPException(422, 'Record mesial and distal surfaces separately for every included tooth')
            if tooth.annotation_provenance == 'not_recorded' or any(surface.annotation_provenance == 'not_recorded' for surface in tooth.surfaces):
                raise HTTPException(422, 'Record whether each annotation was expert-created, corrected, or accepted')
            provenance = {tooth.annotation_provenance, *(surface.annotation_provenance for surface in tooth.surfaces)}
            if 'expert_corrected' in provenance and not row.get('has_prior_review'):
                raise HTTPException(422, 'Corrected provenance requires a prior saved annotation version')
            if 'existing_annotation_accepted' in provenance and not row.get('existing_annotation_available'):
                raise HTTPException(422, 'An existing annotation can be accepted only when it was actually presented')
            if any(surface.finding == 'uncertain' for surface in tooth.surfaces):
                raise HTTPException(422, 'Choose evident, not evident, indeterminate, or not assessable explicitly')


@router.post('/studies/{study_id}/cases/{case_id}/reviews', status_code=201)
def save_review(study_id: str, case_id: str, payload: ReviewInput, user=Depends(store.actor)):
    if study_id == local_expert_quiz.STUDY_ID:
        if not user.get('expert_quiz'):
            raise HTTPException(403, 'Local expert review identity required')
        assigned = local_expert_quiz.assignment(case_id)
        path = local_expert_quiz.image_path(assigned)
        from PIL import Image
        with Image.open(path) as probe:
            width, height = probe.size
        value = local_expert_quiz.study(); row = {**assigned, 'width': width, 'height': height}
        row['has_prior_review'] = bool(local_expert_quiz.history(user, case_id))
        row['existing_annotation_available'] = row['has_prior_review']
        # Temporary landmark-only workflow test bypass. Re-enable validation
        # before collecting research data.
        if payload.assessment.quiz_answers.get('evaluation_mode') not in {'landmark_only', 'model_output_only'}:
            check_assessment(payload.assessment, value, row, payload.decision == 'submitted')
            check_quiz(payload.assessment, row, payload.decision == 'submitted')
        return local_expert_quiz.save(user, case_id, payload)
    if user.get('self_registered'):
        raise HTTPException(403, 'Self-reported reviewers are limited to the local validation assignment')
    value = store.access(study_id, user); row = store.case(study_id, case_id)
    if user['code'] not in value['reviewers'] and not user.get('self_registered'):
        raise HTTPException(403, 'Only assigned reviewers can submit blind assessments')
    store.image_path(study_id, row)
    # Temporary landmark-only workflow test bypass. Re-enable validation
    # before collecting research data.
    landmark_only = payload.assessment.quiz_answers.get('evaluation_mode') in {'landmark_only', 'model_output_only'}
    if not landmark_only:
        check_assessment(payload.assessment, value, row, payload.decision == 'submitted')
        if user.get('expert_quiz'):
            check_quiz(payload.assessment, row, payload.decision == 'submitted')
    with store.transaction():
        history = [r for r in store.events(study_id, 'review', case_id) if r['created_by'] == user['code']]
        previous = history[-1] if history else None
        store.parent_check(payload.parent_id, previous)
        if any(r['decision'] == 'submitted' for r in history) and not payload.revision_reason.strip() and not landmark_only:
            raise HTTPException(422, 'A correction after submission requires a reason and a new version')
        # Once anyone has opened comparison, later corrections are retained but
        # cannot replace the independent reference used for evaluation.
        exposed = bool(store.events(study_id, 'release', case_id))
        if exposed:
            raise HTTPException(409, 'Blind versions are locked after release. Record a separate adjudicated correction.')
        return store.append(study_id, 'review', user, {**payload.model_dump(), 'blind': True,
            'version': len(history)+1, 'original_submission_id': next((r['record_id'] for r in history if r['decision'] == 'submitted'), None)}, case_id)


def release(study_id, case_id, user):
    value = store.released(study_id, case_id, user)
    if not store.events(study_id, 'release', case_id):
        store.append(study_id, 'release', user, {'reference_review_ids': [r['record_id'] for r in store.submitted(study_id, case_id).values()]}, case_id)
    return value


@router.post('/studies/{study_id}/cases/{case_id}/predictions', status_code=201)
def predict(study_id: str, case_id: str, preview: str = '', user=Depends(store.actor)):
    preview = (preview or '').lower()
    preview_mode = preview in {'true', 'tooth', 'upload'}
    if not preview_mode:
        store.require(user, 'researcher')
    if preview_mode:
        value = store.access(study_id, user)
        if preview not in {'tooth', 'upload'} and (user['code'] not in value['reviewers'] or user['code'] not in store.submitted(study_id, case_id)):
            raise HTTPException(403, 'Submit your independent diagnosis before viewing model output')
    else:
        store.require(user, 'researcher'); value = store.access(study_id, user)
    row = store.case(study_id, case_id)
    if store.eligibility(value, row):
        raise HTTPException(422, 'Case is ineligible for this study; resolve provenance in a new study')
    with store.transaction():
        if not preview:
            release(study_id, case_id, user)
        existing = store.latest(study_id, 'prediction', case_id)
        if existing:
            if preview_mode:
                return existing
            raise HTTPException(409, 'Frozen prediction already exists; it cannot be replaced')
        if identities(value['model']) != value['checkpoint_identities'] or load_config().as_dict() != value['inference_configuration']:
            raise HTTPException(409, 'Frozen checkpoint/configuration changed; start a separate study')
        original = cv2.imread(str(store.image_path(study_id, row)), cv2.IMREAD_UNCHANGED)
        # A fresh service avoids silently using an older checkpoint cached by a
        # legacy endpoint. The existing architecture/weights are unchanged.
        detector = tooth.ToothSegmentationService()
        detection = detector.predict(case_id, original)
        if detection['model_status'] != 'available':
            raise HTTPException(503, 'Mask R-CNN unavailable; no prediction saved')
        detection['ground_truth'] = None
        output = {'segmentation': detection, 'landmarks': None}
        if value['model'] == 'maskrcnn_perio_kpt':
            from app import perio_kpt_connected_inference as perio
            connected = perio.ConnectedPerioService().predict(case_id, original, detector=detector)
            if connected['model_status'] != 'available':
                raise HTTPException(503, 'Perio-KPT unavailable; no prediction saved')
            output['landmarks'] = {k: connected[k] for k in ('model_status', 'landmark_model_version', 'rbl_model_status', 'rbl_model_version', 'width', 'height')}
            output['landmarks']['instances'] = [{k: inst[k] for k in ('instance_id', 'bbox', 'root_class', 'landmarks', 'measurements', 'direct_rbl') if k in inst} for inst in connected['instances']]
            from app.anatomy_prediction import service as anatomy_service
            output['upload_testing'] = {
                'image_id': case_id,
                'task': 'unified_research_annotation_review',
                'connected_perio_kpt': connected,
                'full_image_anatomy': anatomy_service.predict(case_id, original),
                'separation': {'datasets_merged': False, 'checkpoints_modified': False, 'expert_annotations_are_model_outputs': False},
                'disclaimer': 'Experimental AI overlays for expert review only; not a diagnosis or treatment recommendation.',
            }
        if identities(value['model']) != value['checkpoint_identities']:
            raise HTTPException(409, 'Checkpoint changed during inference; no prediction saved')
        return store.append(study_id, 'prediction', user, {'model_name': 'Mask R-CNN ResNet-50 FPN' + (' + Perio-KPT' if output['landmarks'] else ''),
            'model_version': detection['model_version'], 'checkpoint_identities': value['checkpoint_identities'],
            'inference_configuration': value['inference_configuration'], 'confidence_threshold': .5, 'mask_threshold': .5,
            'landmark_confidence_threshold': .45, 'input_pixel_sha256': row['pixel_sha256'], 'coordinate_space': 'original_image_pixels',
            'output': output, 'simulated': False, 'unsupported': ['FDI identity', 'clinical diagnosis', 'bone-loss pattern classification', 'clinical stage', 'progression prediction']}, case_id)


@router.get('/studies/{study_id}/cases/{case_id}/comparison')
def comparison(study_id: str, case_id: str, user=Depends(store.actor)):
    with store.transaction():
        release(study_id, case_id, user)
    from app.expert_validation_report import comparison_rows, expert_disagreements
    return {'reviews': list(store.submitted(study_id, case_id).values()), 'reference': store.reference(study_id, case_id),
            'prediction': store.latest(study_id, 'prediction', case_id), 'adjudications': store.events(study_id, 'adjudication', case_id),
            'matching': store.latest(study_id, 'matching', case_id),
            'discrepancies': list({r['discrepancy_id']: r for r in store.events(study_id, 'discrepancy', case_id)}.values()),
            'expert_disagreements': expert_disagreements(study_id, case_id),
            'rows': comparison_rows(study_id, case_id), 'clinical_validation': False}


@router.post('/studies/{study_id}/cases/{case_id}/adjudications', status_code=201)
def adjudicate(study_id: str, case_id: str, payload: AdjudicationInput, user=Depends(store.actor)):
    value = store.released(study_id, case_id, user)
    if user['code'] not in value['adjudicators']:
        raise HTTPException(403, 'An assigned adjudicator must create the consensus reference')
    check_assessment(payload.assessment, value, store.case(study_id, case_id))
    with store.transaction():
        release(study_id, case_id, user)
        store.parent_check(payload.parent_id, store.latest(study_id, 'adjudication', case_id))
        expected = {r['record_id'] for r in store.submitted(study_id, case_id).values()}
        if set(payload.reference_review_ids) != expected:
            raise HTTPException(409, 'Adjudication must cite every current independent submission')
        return store.append(study_id, 'adjudication', user, payload.model_dump(), case_id)


@router.post('/studies/{study_id}/cases/{case_id}/matching', status_code=201)
def matching(study_id: str, case_id: str, payload: MatchingInput, user=Depends(store.actor)):
    value = store.released(study_id, case_id, user)
    if 'researcher' not in user['roles'] and user['code'] not in value['adjudicators']:
        raise HTTPException(403, 'Researcher or adjudicator authorization required')
    with store.transaction():
        release(study_id, case_id, user)
        reference = store.reference(study_id, case_id); prediction = store.latest(study_id, 'prediction', case_id)
        if not reference or not prediction or (payload.reference_id, payload.prediction_id) != (reference['record_id'], prediction['record_id']):
            raise HTTPException(409, 'Matching must cite the current reference and frozen prediction')
        store.parent_check(payload.parent_id, store.latest(study_id, 'matching', case_id))
        keys = {t['tooth_key']: t for t in reference['assessment']['teeth']}
        ids = {i['instance_id'] for i in prediction['output']['segmentation']['instances']}
        if len({m.tooth_key for m in payload.matches}) != len(payload.matches) or len({m.instance_id for m in payload.matches}) != len(payload.matches):
            raise HTTPException(422, 'Correspondence must be one-to-one')
        for m in payload.matches:
            if m.tooth_key not in keys or m.instance_id not in ids or not set(m.root_landmark_map) <= {r['root_id'] for r in keys[m.tooth_key]['roots']}:
                raise HTTPException(422, 'Correspondence refers to an unknown tooth, model instance or root')
            if len(set(m.root_landmark_map.values())) != len(m.root_landmark_map):
                raise HTTPException(422, 'Do not map distinct anatomical roots to the same model landmark')
        return store.append(study_id, 'matching', user, payload.model_dump(), case_id)


@router.post('/studies/{study_id}/cases/{case_id}/discrepancies', status_code=201)
def discrepancy(study_id: str, case_id: str, payload: DiscrepancyInput, user=Depends(store.actor)):
    store.released(study_id, case_id, user)
    with store.transaction():
        release(study_id, case_id, user)
        history = [r for r in store.events(study_id, 'discrepancy', case_id) if r['discrepancy_id'] == payload.discrepancy_id] if payload.discrepancy_id else []
        if payload.discrepancy_id and not history:
            raise HTTPException(404, 'Discrepancy not found')
        store.parent_check(payload.parent_id, history[-1] if history else None)
        if payload.status == 'adjudicated':
            value = store.study(study_id)
            if user['code'] not in value['adjudicators']:
                raise HTTPException(403, 'Only an assigned adjudicator can resolve a discrepancy')
            adj = store.latest(study_id, 'adjudication', case_id)
            if not adj or payload.adjudication_id != adj['record_id']:
                raise HTTPException(422, 'Resolution requires the current adjudicated reference')
        from app.expert_validation_report import comparison_rows
        component = 'landmark_' if payload.component == 'landmark' else payload.component
        rows = [r for r in comparison_rows(study_id, case_id) if (not payload.tooth_key or r['tooth_key'] == payload.tooth_key)
                and (not payload.surface or r['surface'] == payload.surface) and r['component'].startswith(component)]
        ref = store.reference(study_id, case_id)
        if payload.tooth_key and payload.tooth_key not in {t['tooth_key'] for t in ref['assessment']['teeth']}:
            raise HTTPException(422, 'Discrepancy tooth key is not in the current reference')
        return store.append(study_id, 'discrepancy', user, {**payload.model_dump(), 'discrepancy_id': payload.discrepancy_id or uuid.uuid4().hex,
            'comparison_snapshot': rows, 'reference_id': ref['record_id'],
            'final_adjudicated_reference': ref['assessment'] if payload.status == 'adjudicated' else None}, case_id)


@router.post('/studies/{study_id}/questionnaires', status_code=201)
def questionnaire(study_id: str, payload: Questionnaire, user=Depends(store.actor)):
    value = store.access(study_id, user)
    if user['code'] not in value['reviewers'] + value['adjudicators']:
        raise HTTPException(403, 'Questionnaire is for assigned experts')
    with store.transaction():
        return store.append(study_id, 'questionnaire', user, {**payload.model_dump(), 'diagnostic_accuracy_evidence': False})


@router.get('/studies/{study_id}/report')
def report(study_id: str, user=Depends(store.actor)):
    store.require(user, 'researcher'); store.access(study_id, user)
    from app.expert_validation_report import build_report
    with store.transaction():
        for row in store.events(study_id, 'case'):
            if store.ready(study_id, row['case_id']):
                release(study_id, row['case_id'], user)
        return build_report(study_id)


@router.get('/studies/{study_id}/export')
def export(study_id: str, user=Depends(store.actor)):
    store.require(user, 'researcher'); value = store.access(study_id, user)
    from app.expert_validation_report import build_report, readable_report, comparison_rows, expert_disagreements
    # No cross-review export can bypass case-level blinding.
    with store.transaction():
        for row in store.events(study_id, 'case'):
            if store.events(study_id, 'review', row['case_id']) and not store.ready(study_id, row['case_id']):
                raise HTTPException(403, 'Finish all assigned blind reviews before exporting assessments')
            if store.ready(study_id, row['case_id']):
                release(study_id, row['case_id'], user)
        metrics = build_report(study_id)
        all_rows = store.events(study_id)
        payloads = {'manifest': store.case_rows(study_id),
                    'eligibility_history': [r for r in all_rows if r['kind'] == 'eligibility'],
                    'calibration_history': [r for r in all_rows if r['kind'] == 'calibration'],
                    'expert_annotations': [r for r in all_rows if r['kind'] == 'review'],
                    'model_predictions': [r for r in all_rows if r['kind'] == 'prediction'],
                    'adjudications': [r for r in all_rows if r['kind'] == 'adjudication'],
                    'disagreements': [r for r in all_rows if r['kind'] == 'discrepancy'],
                    'expert_disagreements': [r for c in store.case_rows(study_id) if store.ready(study_id, c['case_id']) for r in expert_disagreements(study_id, c['case_id'])],
                    'matching': [r for r in all_rows if r['kind'] == 'matching'],
                    'questionnaires': [r for r in all_rows if r['kind'] == 'questionnaire'],
                    'comparisons': [v for r in all_rows if r['kind'] == 'case' and store.ready(study_id, r['case_id']) for v in comparison_rows(study_id, r['case_id'])],
                    'evaluation': metrics, 'exclusions_and_uncertainty': metrics['exclusions_and_uncertainty'],
                    'metadata': {'exported_at': store.now(), 'study': value, 'schema_version': 1,
                                 'privacy': 'Pseudonymous research records. Free text requires operator privacy review before sharing.'}}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name, data in payloads.items():
                archive.writestr(name + '.json', json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
            archive.writestr('report.md', readable_report(metrics))
    return Response(buffer.getvalue(), media_type='application/zip', headers={'Content-Disposition': f'attachment; filename="{study_id}-validation.zip"', 'Cache-Control': 'no-store'})
