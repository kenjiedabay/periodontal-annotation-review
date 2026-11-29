"""Append-only study events and local operator-provisioned credentials."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import uuid

import cv2
from fastapi import Header, HTTPException, Request
import numpy as np

from app.review_foundation import _append_json, _atomic_json

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / 'datasets/review/expert_validation_v1'
CREDENTIALS = PROJECT / 'datasets/review/expert_validation_credentials.json'
LOCK = threading.RLock()
_EXPOSURE_CACHE = None


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(image):
    # Same grayscale pixels in PNG/JPEG-compatible containers cannot be renamed
    # into new cases. Near duplicates still require a human provenance audit.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return digest(str(gray.shape).encode() + str(gray.dtype).encode() + gray.tobytes())


def accounts():
    if not CREDENTIALS.is_file():
        raise HTTPException(503, 'Expert validation access is not configured. Run the local provisioning script.')
    return json.loads(CREDENTIALS.read_text(encoding='utf-8'))['accounts']


def self_register_reviewer(display_name):
    normalized = ' '.join(display_name.split())
    code = 'self-' + digest(normalized.casefold().encode())[:24]
    with transaction():
        data = json.loads(CREDENTIALS.read_text(encoding='utf-8')) if CREDENTIALS.is_file() else {'schema_version': 1, 'accounts': []}
        named = next((row for row in data.get('accounts', [])
                      if 'reviewer' in row.get('roles', []) and row.get('display_name', '').casefold() == normalized.casefold()), None)
        if named:
            return named
        existing = next((row for row in data.get('accounts', []) if row['code'] == code), None)
        if existing:
            if existing.get('display_name', '').casefold() != normalized.casefold() or not existing.get('self_registered'):
                raise HTTPException(409, 'Expert identity collision; use a distinct full name')
            return existing
        row = {'code': code, 'display_name': normalized, 'roles': ['reviewer'], 'qualified': False,
               'qualification': 'SELF-REPORTED / UNVERIFIED', 'self_registered': True,
               'token_sha256': None, 'created_at': now()}
        data.setdefault('accounts', []).append(row)
        _atomic_json(CREDENTIALS, data)
        return row


def local_request(request: Request):
    from urllib.parse import urlparse
    if not request.client or request.client.host not in {'127.0.0.1', '::1'}:
        raise HTTPException(403, 'Expert-name selection requires a loopback connection')
    origin = request.headers.get('origin')
    if origin and urlparse(origin).hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise HTTPException(403, 'Expert-name selection requires a local browser origin')


def actor(request: Request, authorization: str | None = Header(default=None)):
    if authorization and authorization.startswith('Local '):
        local_request(request)
        code = authorization[6:]
        for account in accounts():
            if account['code'] == code:
                return {**{k: v for k, v in account.items() if k != 'token_sha256'},
                        'expert_quiz': 'reviewer' in account.get('roles', [])}
        raise HTTPException(401, 'Unknown expert identity')
    if not authorization or not authorization.startswith('Bearer '):
        raise HTTPException(401, 'A provisioned access token is required')
    token_hash = digest(authorization[7:].encode())
    for account in accounts():
        import hmac
        if hmac.compare_digest(account.get('token_sha256') or '', token_hash):
            public = {k: v for k, v in account.items() if k != 'token_sha256'}
            return {**public, 'expert_quiz': bool(account.get('expert_quiz'))}
    raise HTTPException(401, 'Invalid access token')


def require(user, role):
    if role not in user['roles']:
        raise HTTPException(403, f'{role} authorization required')


def safe(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]{2,80}', value):
        raise HTTPException(422, 'Invalid record identifier')
    return value


def folder(study_id):
    return ROOT / safe(study_id)


def study(study_id):
    path = folder(study_id) / 'study.json'
    if not path.is_file():
        raise HTTPException(404, 'Study not found')
    return json.loads(path.read_text(encoding='utf-8'))


def access(study_id, user):
    value = study(study_id)
    if 'researcher' not in user['roles'] and not user.get('self_registered') and user['code'] not in value['reviewers'] + value['adjudicators']:
        raise HTTPException(403, 'Not assigned to this study')
    return value


def category(row):
    code = row.get('dataset_code', '').lower().replace('-', '_')
    return code if code in {'denpar', 'perio_kpt', 'brar', 'gingivitis_mgi'} else None




def events(study_id, kind=None, case_id=None):
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in (folder(study_id) / 'events').glob('*.json')]
    return sorted([r for r in rows if (kind is None or r['kind'] == kind) and (case_id is None or r.get('case_id') == case_id)], key=lambda r: (r['created_at'], r['record_id']))


def latest(study_id, kind, case_id=None):
    rows = events(study_id, kind, case_id)
    return rows[-1] if rows else None


def append(study_id, kind, user, data, case_id=None):
    record = {**data, 'schema_version': 1, 'study_id': study_id, 'study_version': 1,
              'kind': kind, 'record_id': uuid.uuid4().hex, 'created_at': now(), 'created_by': user['code']}
    if case_id:
        record['case_id'] = case_id
    _append_json(folder(study_id) / 'events' / (record['record_id'] + '.json'), record)
    return record


@contextmanager
def transaction():
    # An OS exclusive file also prevents concurrent writes across worker processes.
    # On abnormal process termination an operator must remove the stale lock.
    with LOCK:
        ROOT.mkdir(parents=True, exist_ok=True)
        path = ROOT / '.write.lock'
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise HTTPException(409, 'Study store is busy. Retry; an operator must inspect a stale crash lock.') from error
        try:
            os.write(fd, str(os.getpid()).encode())
            yield
        finally:
            os.close(fd)
            path.unlink()


def case(study_id, case_id):
    safe(case_id)
    row = latest(study_id, 'case', case_id)
    if not row:
        raise HTTPException(404, 'Case not found')
    disposition = latest(study_id, 'eligibility', case_id)
    if disposition:
        row = {**row, 'eligibility': disposition['eligibility'], 'exclusion_reason': disposition['reason'],
               'eligibility_record_id': disposition['record_id']}
    return row


def case_rows(study_id):
    return [case(study_id, row['case_id']) for row in events(study_id, 'case')]


def image_path(study_id, row):
    path = folder(study_id) / 'images' / (row['case_id'] + '.png')
    if not path.is_file() or file_hash(path) != row['stored_sha256']:
        raise HTTPException(409, 'Frozen image is missing or changed')
    return path


def submitted(study_id, case_id):
    found = {}
    for row in events(study_id, 'review', case_id):
        if row['decision'] == 'submitted':
            found[row['created_by']] = row
    return found


def ready(study_id, case_id):
    return set(study(study_id)['reviewers']) <= set(submitted(study_id, case_id))


def released(study_id, case_id, user):
    value = access(study_id, user)
    if not ready(study_id, case_id):
        raise HTTPException(403, 'All assigned experts must submit independently before comparison, adjudication or export')
    if user['code'] in value['reviewers'] and user['code'] not in submitted(study_id, case_id):
        raise HTTPException(403, 'Submit your own blind assessment first')
    return value


def reference(study_id, case_id):
    adjudication = latest(study_id, 'adjudication', case_id)
    return adjudication or submitted(study_id, case_id).get(study(study_id)['protocol']['reference_reviewer'])


def parent_check(parent_id, previous):
    if parent_id != (previous['record_id'] if previous else None):
        raise HTTPException(409, 'A newer version exists. Reload before saving.')


def exposure_index():
    """Read-only exact-pixel screen of locally available DenPAR/Perio-KPT images.

    Cache invalidates on source size/mtime changes. This does not establish
    patient independence or cover transformed/near-duplicate external images.
    """
    global _EXPOSURE_CACHE
    roots = [PROJECT / 'datasets/sources/denpar/Dataset', PROJECT / 'datasets/prepared/project_dataset/raw',
             PROJECT / 'datasets/sources/perio_kpt/extracted']
    per_root = [[p.resolve() for p in root.rglob('*')
                 if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
                 and not any('mask' in part.lower() for part in p.parts)] if root.is_dir() else [] for root in roots]
    paths = sorted({p for items in per_root for p in items})
    signature = ([len(items) for items in per_root], [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths])
    if _EXPOSURE_CACHE and _EXPOSURE_CACHE[0] == signature:
        return _EXPOSURE_CACHE[1]
    hashes = set(); unreadable = 0
    for path in paths:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            unreadable += 1
        else:
            hashes.add(pixel_hash(image))
    result = dict(hashes=hashes, scanned=len(paths), unreadable=unreadable,
                  scope='Local DenPAR, project raw images and Perio-KPT; all treated as previously exposed',
                  source_image_counts=[len(items) for items in per_root],
                  complete=all(per_root) and unreadable == 0)
    _EXPOSURE_CACHE = (signature, result)
    return result


def other_cases():
    return [row for path in ROOT.glob('study-*/study.json') for row in events(path.parent.name, 'case')]


def assert_legacy_ai_access(image_bytes):
    """Study images must use the authorized, frozen, audited inference route."""
    registered = other_cases() if ROOT.exists() else []
    if not registered:
        return
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        return
    px = pixel_hash(image)
    for row in registered:
        if row['pixel_sha256'] == px:
            raise HTTPException(403, 'Registered study image: use the authenticated frozen study inference workflow')


def eligibility(value, row):
    reasons = []
    if row['eligibility'] != 'eligible':
        reasons.append(row['exclusion_reason'] or row['eligibility'])
    if row['split'] == 'Testing' and value['purpose'] != 'historical_image_expert_reference_review':
        reasons.append('Historical Testing is excluded from validation')
    if value['purpose'] == 'independent_final':
        if row['split'] != 'independent_holdout' or not row['never_used_for_development']:
            reasons.append('Training/development/exposed cases are not independent final evaluation')
        if not row['exposure_screen']['complete'] or row['exposure_screen']['known_pixel_match']:
            reasons.append('Exact-image exposure screen incomplete or matched a development source')
        for other in other_cases():
            if other['case_id'] == row['case_id']:
                continue
            if other['pixel_sha256'] == row['pixel_sha256']:
                reasons.append('Duplicate image in another study')
            if row['patient_group'] and other['patient_group'] == row['patient_group'] and other['split'] != 'independent_holdout':
                reasons.append('Possible patient overlap with development/historical data')
    return list(dict.fromkeys(reasons))


def scoring_blockers(study_id):
    """Opt-in study-wide gate; comparisons/review remain accessible for adjudication."""
    value = study(study_id)
    if not value['protocol'].get('require_adjudication_before_scoring', False):
        return []
    blockers = []
    for row in case_rows(study_id):
        if eligibility(value, row):
            continue
        cid = row['case_id']
        reasons = []
        if not ready(study_id, cid):
            reasons.append('Assigned blind reviews incomplete')
        if not latest(study_id, 'adjudication', cid):
            reasons.append('Required adjudication incomplete')
        disputes = {r['discrepancy_id']: r for r in events(study_id, 'discrepancy', cid)}
        if any(r['status'] == 'unresolved' for r in disputes.values()):
            reasons.append('Unresolved discrepancies')
        if reasons:
            blockers.append({'case_id': cid, 'reasons': reasons})
    return blockers
