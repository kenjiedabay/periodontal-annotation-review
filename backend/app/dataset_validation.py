"""Task-scoped dataset review. Source files are read-only; reviews are versioned."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app import association_review
from app.review_foundation import assert_ai_access

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / 'datasets/review/guided_validation'
LOCK = threading.Lock()
router = APIRouter(prefix='/api/dataset-validation', tags=['dataset validation'])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalog():
    entries = []
    for row in association_review._queue()['entries']:
        entries.append(dict(case_id='denpar-' + row['stable_image_id'].replace(':', '-'),
                            dataset='DenPAR', partition=row['source_partition'], source_id=row['source_image_id'],
                            sampling='Targeted pilot', flag=row['primary_selection_reason']))
    manifest = ROOT / 'artifacts/gingivitis-image-level-split-v2/split_manifest.csv'
    if manifest.exists():
        with manifest.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                if row['frozen_split'] not in ('Training', 'Validation'):
                    continue
                entries.append(dict(case_id='gingivitis-' + row['record_id'].replace(':', '-'),
                                    dataset='Gingivitis', partition=row['frozen_split'], source_id=row['image_id'],
                                    original_split=row['original_split'], expected_hash=row['image_sha256'],
                                    sampling='Development inventory', flag=''))
    return entries


def entry(case_id):
    found = next((row for row in catalog() if row['case_id'] == case_id), None)
    if not found:
        raise HTTPException(404, 'Case is not in the development review queue')
    return found


def source(row):
    if row['dataset'] == 'DenPAR':
        proposal = association_review._association(row['partition'], row['source_id'])
        candidates = [ROOT / proposal['source_image_path'],
                      ROOT / 'datasets/sources/denpar/Dataset' / row['partition'] / 'Images' / (row['source_id'] + '.jpg'),
                      ROOT / 'datasets/prepared/project_dataset/raw' / (row['source_id'] + '.jpg')]
        expected = proposal['source_image_sha256']
    else:
        base = ROOT / 'datasets/sources/gingivitis_image_captioning/A DENTAL INTRAORAL IMAGE DATASET OF GINGIVITIS FOR IMAGE CAPTIONING/Dataset/Dataset'
        candidates = [base / row['original_split'] / 'Images' / (row['source_id'] + '.jpg')]
        expected = row['expected_hash']
    for path in candidates:
        if path.is_file() and digest(path) == expected:
            return path, expected
    raise HTTPException(409, 'Original image is missing or its hash does not match the frozen manifest. Researcher action required.')


def history(case_id, reviewer):
    folder = RECORDS / reviewer / case_id
    return sorted([json.loads(p.read_text(encoding='utf-8')) for p in folder.glob('*.json')], key=lambda r: r['created_at'])


def reviewer_check(reviewer):
    import re
    if not re.fullmatch(r'[A-Za-z0-9_-]{2,64}', reviewer):
        raise HTTPException(422, 'Use 2–64 letters, digits, hyphens or underscores for the reviewer ID')


@router.get('/queue')
def queue(reviewer: str):
    reviewer_check(reviewer)
    rows = catalog()
    for row in rows:
        records = history(row['case_id'], reviewer)
        row['latest'] = records[-1] if records else None
        row.pop('expected_hash', None)
        row.pop('original_split', None)
    return {'entries': rows, 'patient_independence': 'UNVERIFIED'}


@router.get('/cases/{case_id}/image')
def image(case_id: str):
    path, _ = source(entry(case_id))
    return FileResponse(path, headers={'Cache-Control': 'no-store'})


@router.get('/cases/{case_id}')
def detail(case_id: str):
    row = entry(case_id)
    path, sha = source(row)
    assert_ai_access(row['source_id'], path.read_bytes())
    with Image.open(path) as im:
        width, height = im.size
        im.verify()
    shapes = []
    if row['dataset'] == 'DenPAR':
        proposal = association_review._association(row['partition'], row['source_id'])
        for p in proposal['landmark_proposals']:
            shapes.append({'kind': 'point', 'label': p['landmark_type'], 'points': [p['original_coordinate']]})
        for p in proposal['bone_line_proposals']:
            shapes.append({'kind': 'line', 'label': 'bone line', 'points': p['original_points']})
        annotation_hash = hashlib.sha256(json.dumps(proposal, sort_keys=True).encode()).hexdigest()
        label = 'Existing structural coordinates; tooth correspondence remains provisional'
    else:
        labels = path.parent.parent / 'Labels' / (path.stem + '.txt')
        if not labels.is_file():
            raise HTTPException(409, 'Source label file is missing')
        annotation_hash = digest(labels)
        for line in labels.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            cls, x, y, w, h = map(float, line.split())
            class_names = {0: 'Tooth', 1: 'Gingiva', 2: 'MGI0', 3: 'MGI1', 4: 'MGI2', 5: 'MGI3', 6: 'MGI4'}
            shapes.append({'kind': 'box', 'label': class_names.get(int(cls), 'Unknown class ' + str(int(cls))),
                           'points': [[(x-w/2)*width, (y-h/2)*height], [w*width, h*height]]})
        label = 'Source regions: Tooth, Gingiva and MGI0–MGI4. Review against the source annotation protocol; these are not periodontitis diagnoses'
    return {'width': width, 'height': height, 'image_hash': sha, 'annotation_hash': annotation_hash,
            'shapes': shapes, 'annotation_note': label, 'annotation_count': len(shapes)}


class Review(BaseModel):
    model_config = ConfigDict(extra='forbid')
    reviewer: str = Field(pattern=r'^[A-Za-z0-9_-]{2,64}$')
    parent_id: str | None = None
    image_hash: str
    annotation_hash: str
    task: Literal['image_suitability', 'annotation_review']
    quality: Literal['', 'suitable', 'limited', 'unusable'] = ''
    correspondence: Literal['', 'correct', 'incorrect', 'uncertain', 'not_assessed'] = ''
    accuracy: Literal['', 'acceptable', 'correction_needed', 'cannot_assess', 'not_assessed'] = ''
    completeness: Literal['', 'complete', 'missing', 'cannot_assess', 'not_assessed'] = ''
    decision: Literal['draft', 'approved', 'needs_correction', 'uncertain', 'excluded'] = 'draft'
    reasons: list[Literal['blur', 'cropped_anatomy', 'wrong_region', 'missing_annotation', 'inaccurate_annotation', 'unclear_label', 'other']] = []
    notes: str = Field(default='', max_length=4000)

    @model_validator(mode='after')
    def check_decision(self):
        if self.decision == 'draft':
            return self
        if not self.quality:
            raise ValueError('Assess image suitability first')
        if self.decision != 'approved' and not self.reasons and not self.notes.strip():
            raise ValueError('Choose a reason or add a note')
        if self.decision == 'approved':
            if self.quality != 'suitable':
                raise ValueError('Only suitable images can be approved')
            if self.task == 'annotation_review' and (self.correspondence, self.accuracy, self.completeness) != ('correct', 'acceptable', 'complete'):
                raise ValueError('Complete all annotation checks before approving')
        return self


@router.post('/cases/{case_id}/reviews', status_code=201)
def save(case_id: str, payload: Review):
    row = entry(case_id)
    current = detail(case_id)
    if (payload.image_hash, payload.annotation_hash) != (current['image_hash'], current['annotation_hash']):
        raise HTTPException(409, 'Source changed. Reload the case before reviewing.')
    with LOCK:
        records = history(case_id, payload.reviewer)
        if payload.parent_id != (records[-1]['record_id'] if records else None):
            raise HTTPException(409, 'A newer review exists. Reload the queue before continuing.')
        record = {**payload.model_dump(), 'record_id': str(uuid.uuid4()), 'case_id': case_id,
                  'dataset': row['dataset'], 'partition': row['partition'], 'sampling': row['sampling'],
                  'created_at': datetime.now(timezone.utc).isoformat(), 'schema_version': 1,
                  'review_mode': 'existing_annotation_review', 'clinical_validation': False}
        folder = RECORDS / payload.reviewer / case_id
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (record['record_id'] + '.json')
        temp = folder / (record['record_id'] + '.tmp')
        temp.write_text(json.dumps(record, indent=2), encoding='utf-8')
        os.replace(temp, target)
    return record


@router.get('/export')
def export(reviewer: str):
    reviewer_check(reviewer)
    rows = queue(reviewer)['entries']
    return {'schema_version': 1, 'reviewer': reviewer, 'entries': rows,
            'history': [r for row in rows for r in history(row['case_id'], reviewer)],
            'scope': 'Development dataset review only. Targeted pilot results are not population error estimates.',
            'patient_independence': 'UNVERIFIED', 'clinical_validation': False}
