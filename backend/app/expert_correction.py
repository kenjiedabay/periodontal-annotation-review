"""Small assisted structural-correction batch with immutable expert versions.

Clinical records are captured as unverified evidence, never inferred from images.
No endpoint trains a model or turns a correction into a disease/progression label.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import threading
import uuid
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app import dataset_validation as dataset

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'configs/expert_correction_batch_v1.json'
RECORDS = ROOT / 'datasets/review/expert_corrections_v1'
LOCK = threading.Lock()
router = APIRouter(prefix='/api/expert-correction', tags=['expert correction'])
FDI_PATTERN = r'^[1-4][1-8]$'


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class Annotation(StrictModel):
    annotation_id: str = Field(min_length=1, max_length=120, pattern=r'^[A-Za-z0-9:_-]+$')
    label: Literal['cej', 'apex', 'bone_crest', 'bone_line']
    state: Literal['visible', 'not_visible', 'uncertain', 'not_applicable', 'rejected'] = 'visible'
    points: list[tuple[float, float]] = Field(default_factory=list, max_length=1000)
    tooth_ids: list[str] = Field(default_factory=list, max_length=8)
    surface: Literal['unassigned', 'mesial', 'distal', 'interproximal', 'whole_tooth'] = 'unassigned'
    reviewed: bool = False
    note: str = Field(default='', max_length=1000)

    @model_validator(mode='after')
    def validate_geometry(self):
        import re
        if len(set(self.tooth_ids)) != len(self.tooth_ids) or any(not re.fullmatch(FDI_PATTERN, t) for t in self.tooth_ids):
            raise ValueError('Use unique permanent-tooth FDI numbers, such as 11 or 36')
        if self.state != 'visible' and self.points:
            raise ValueError('Non-visible states must not contain coordinates')
        if self.state == 'visible':
            if self.label == 'bone_line':
                if len(self.points) < 2 or len(set(self.points)) < 2:
                    raise ValueError('A visible bone line needs at least two distinct points')
            elif len(self.points) != 1:
                raise ValueError('A visible landmark needs exactly one point')
        if self.reviewed and self.state != 'visible' and not self.note.strip():
            raise ValueError('Explain the non-visible or rejected annotation')
        return self


class Visit(StrictModel):
    record_reference: str = Field(min_length=1, max_length=120, pattern=r'^[A-Za-z0-9_.:-]+$')
    visit_date: date
    tooth_fdi: str = Field(pattern=FDI_PATTERN)
    site: Literal['MB', 'B', 'DB', 'ML', 'L', 'DL']
    cal_mm: float | None = Field(default=None, ge=0, le=30)
    probing_depth_mm: float | None = Field(default=None, ge=0, le=20)
    bleeding_on_probing: bool | None = None
    treatment_context: str = Field(default='', max_length=500)

    @model_validator(mode='after')
    def measurement_required(self):
        if self.cal_mm is None and self.probing_depth_mm is None and self.bleeding_on_probing is None:
            raise ValueError('A visit must include at least one recorded clinical measurement')
        return self


class ClinicalEvidence(StrictModel):
    patient_group_id: str = Field(default='', max_length=64, pattern=r'^[A-Za-z0-9_-]*$')
    clinician_id: str = Field(default='', max_length=64, pattern=r'^[A-Za-z0-9_-]*$')
    record_reference: str = Field(default='', max_length=120, pattern=r'^[A-Za-z0-9_.:-]*$')
    examination_date: date | None = None
    diagnosis: Literal['not_available', 'periodontal_health', 'gingivitis', 'periodontitis', 'other'] = 'not_available'
    stage: Literal['not_available', 'I', 'II', 'III', 'IV'] = 'not_available'
    grade: Literal['not_available', 'A', 'B', 'C'] = 'not_available'
    visits: list[Visit] = Field(default_factory=list, max_length=100)
    notes: str = Field(default='', max_length=2000)

    @model_validator(mode='after')
    def require_reference(self):
        if self.diagnosis != 'not_available' or self.visits:
            if not all((self.patient_group_id, self.clinician_id, self.record_reference, self.examination_date)):
                raise ValueError('Clinical evidence requires an anonymous patient group, clinician, record reference and examination date')
        if (self.stage != 'not_available' or self.grade != 'not_available') and self.diagnosis != 'periodontitis':
            raise ValueError('Record stage/grade only for a documented periodontitis diagnosis')
        keys = [(v.visit_date, v.tooth_fdi, v.site) for v in self.visits]
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate visit date/tooth/site entries are not allowed')
        return self


class Submission(StrictModel):
    reviewer: str = Field(pattern=r'^[A-Za-z0-9_-]{2,64}$')
    parent_id: str | None = None
    image_hash: str
    annotation_hash: str
    annotations: list[Annotation] = Field(max_length=500)
    quality: Literal['not_assessed', 'suitable', 'limited', 'unusable'] = 'not_assessed'
    decision: Literal['draft', 'approved', 'needs_second_review', 'excluded'] = 'draft'
    notes: str = Field(default='', max_length=4000)
    clinical: ClinicalEvidence = Field(default_factory=ClinicalEvidence)


def manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def batch_entry(case_id):
    row = next((x for x in manifest()['entries'] if x['case_id'] == case_id), None)
    if not row or row['partition'] != 'Training':
        raise HTTPException(404, 'Case is not in the frozen Training correction batch')
    return row


def records(case_id, reviewer):
    dataset.reviewer_check(reviewer)
    batch_entry(case_id)
    return sorted([json.loads(p.read_text(encoding='utf-8')) for p in (RECORDS / reviewer / case_id).glob('*.json')], key=lambda x: x['created_at'])


def source_detail(case_id):
    entry = batch_entry(case_id)
    info = dataset.detail(case_id)  # Checks image hash and existing independent-review blinding.
    if any(info[k] != entry[k] for k in ('image_hash', 'annotation_hash', 'width', 'height')):
        raise HTTPException(409, 'Frozen source changed. Resolve provenance before editing this case.')
    proposal = dataset.association_review._association('Training', entry['source_id'])
    annotations = []
    for p in proposal['landmark_proposals']:
        annotations.append(Annotation(annotation_id=p['source_annotation_id'], label=p['landmark_type'], points=[p['original_coordinate']]).model_dump())
    for p in proposal['bone_line_proposals']:
        annotations.append(Annotation(annotation_id=p['source_polyline_id'], label='bone_line', points=p['original_points']).model_dump())
    return {**entry, 'annotations': annotations, 'coordinate_space': 'original_image_pixels',
            'source_role': 'Existing structural proposal, not an independent reference or a live model prediction'}


def clinical_status(evidence):
    visits = evidence.get('visits', [])
    groups = {}
    for v in visits:
        groups.setdefault((v['tooth_fdi'], v['site']), []).append(v)
    pairs = []
    for (tooth, site), items in groups.items():
        ordered = sorted(items, key=lambda x: x['visit_date'])
        for left, right in zip(ordered, ordered[1:]):
            if left['cal_mm'] is not None and right['cal_mm'] is not None:
                pairs.append({'tooth_fdi': tooth, 'site': site, 'baseline_date': left['visit_date'],
                              'followup_date': right['visit_date'], 'interval_days': (date.fromisoformat(right['visit_date']) - date.fromisoformat(left['visit_date'])).days,
                              'cal_change_mm': right['cal_mm'] - left['cal_mm'], 'status': 'UNVERIFIED'})
    return {'diagnosis': 'UNVERIFIED' if evidence.get('diagnosis', 'not_available') != 'not_available' else 'NOT AVAILABLE',
            'severity': 'UNVERIFIED' if evidence.get('stage', 'not_available') != 'not_available' else 'NOT AVAILABLE',
            'longitudinal_pairs': pairs, 'progression_forecast': 'BLOCKED',
            'reason': 'Entered clinical evidence requires source/linkage audit. Observed change and grade are not a validated forecast.'}


def comparison(source, corrected):
    original = {x['annotation_id']: x for x in source}
    rows = []
    for item in corrected:
        previous = original.get(item['annotation_id'])
        displacement = None
        if previous and item['state'] == 'visible' and len(previous['points']) == len(item['points']):
            displacement = sum(math.dist(a, b) for a, b in zip(previous['points'], item['points'])) / len(item['points'])
        rows.append({'annotation_id': item['annotation_id'], 'change': 'added' if previous is None else 'unchanged_geometry' if previous['points'] == item['points'] and item['state'] == 'visible' else 'edited',
                     'mean_vertex_displacement_px': displacement, 'state': item['state']})
    return {'comparison_type': 'source_proposal_vs_expert', 'is_model_performance': False, 'items': rows}


def readiness(latest):
    approved = [r for r in latest if r and r['decision'] == 'approved']
    return {'structural_correction': {'status': 'PARTIAL' if approved else 'BLOCKED', 'approved_cases': len(approved),
                                    'reason': 'Assisted Training corrections can be exported for a later controlled experiment; no training has run.'},
            'disease_detection': {'status': 'BLOCKED', 'reason': 'Requires verified image-linked clinical diagnoses and an evaluation protocol.'},
            'clinical_severity': {'status': 'BLOCKED', 'reason': 'Requires verified clinician staging and supporting examination evidence.'},
            'progression_forecast': {'status': 'BLOCKED', 'reason': 'Requires verified same-patient/site dated outcomes, treatment context and independent evaluation.'},
            'patient_independence': 'UNVERIFIED', 'training_started': False}


@router.get('/batch')
def batch(reviewer: str):
    dataset.reviewer_check(reviewer)
    rows = []
    for item in manifest()['entries']:
        history = records(item['case_id'], reviewer)
        latest = history[-1] if history else None
        rows.append({**item, 'latest': {key: latest[key] for key in ('record_id', 'decision', 'created_at')} if latest else None})
    return {'batch_id': manifest()['batch_id'], 'entries': rows, 'readiness': readiness([x['latest'] for x in rows])}


@router.get('/cases/{case_id}')
def get_case(case_id: str, reviewer: str):
    dataset.reviewer_check(reviewer)
    info = source_detail(case_id)
    history = records(case_id, reviewer)
    return {'source': info, 'latest': history[-1] if history else None, 'version_count': len(history)}


@router.post('/cases/{case_id}/records', status_code=201)
def save(case_id: str, payload: Submission):
    info = source_detail(case_id)
    if (payload.image_hash, payload.annotation_hash) != (info['image_hash'], info['annotation_hash']):
        raise HTTPException(409, 'Source hash mismatch. Reload before saving.')
    original = {x['annotation_id']: x for x in info['annotations']}
    ids = [x.annotation_id for x in payload.annotations]
    if len(ids) != len(set(ids)) or not set(original).issubset(ids):
        raise HTTPException(422, 'Keep every source annotation, using a rejected/non-visible state when needed. IDs must be unique.')
    for item in payload.annotations:
        if item.annotation_id in original and item.label != original[item.annotation_id]['label']:
            raise HTTPException(422, 'Source annotation types are immutable; reject the old annotation and add the correct type.')
        if item.annotation_id not in original and not item.annotation_id.startswith('expert-'):
            raise HTTPException(422, 'New annotation IDs must start with expert-')
        if any(not (0 <= x < info['width'] and 0 <= y < info['height']) for x, y in item.points):
            raise HTTPException(422, 'All coordinates must be inside the original image')
        if item.reviewed and item.state == 'visible' and (not item.tooth_ids or item.surface == 'unassigned'):
            raise HTTPException(422, 'Confirm tooth correspondence and surface before confirming a visible annotation')
        if item.label != 'bone_line' and len(item.tooth_ids) > 1:
            raise HTTPException(422, 'Each landmark belongs to one confirmed tooth')
        if item.surface == 'interproximal' and item.label != 'bone_line':
            raise HTTPException(422, 'Interproximal-pair scope is reserved for bone lines')
        if item.reviewed and item.state == 'visible':
            required_teeth = 2 if item.surface == 'interproximal' else 1
            if len(item.tooth_ids) != required_teeth:
                raise HTTPException(422, 'Confirm two teeth for an interproximal bone line, or one tooth for a single-tooth surface. Split longer lines if needed.')
    if payload.decision == 'approved':
        if payload.quality != 'suitable' or not any(a.state == 'visible' for a in payload.annotations):
            raise HTTPException(422, 'Approval requires a suitable image and at least one visible annotation')
        if any(not a.reviewed or a.state == 'uncertain' for a in payload.annotations):
            raise HTTPException(422, 'Confirm every annotation and resolve uncertainty before approval')
    if payload.decision in ('needs_second_review', 'excluded') and not payload.notes.strip():
        raise HTTPException(422, 'Explain why the case needs another review or is excluded')
    with LOCK:
        history = records(case_id, payload.reviewer)
        if payload.parent_id != (history[-1]['record_id'] if history else None):
            raise HTTPException(409, 'A newer version exists. Return to the batch and reopen this case.')
        body = payload.model_dump(mode='json')
        record = {**body, 'record_id': str(uuid.uuid4()), 'schema_version': 1, 'case_id': case_id,
                  'batch_id': manifest()['batch_id'], 'source_partition': 'Training', 'review_mode': 'assisted_correction',
                  'created_at': datetime.now(timezone.utc).isoformat(), 'coordinate_space': 'original_image_pixels',
                  'source_annotations': info['annotations'], 'comparison': comparison(info['annotations'], body['annotations']),
                  'clinical_evidence_status': clinical_status(body['clinical']), 'clinical_validation': False}
        folder = RECORDS / payload.reviewer / case_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (record['record_id'] + '.json')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(record, indent=2), encoding='utf-8')
        os.replace(temp, path)
    return record


@router.get('/export')
def export(reviewer: str):
    data = batch(reviewer)
    approved = []
    for row in data['entries']:
        history = records(row['case_id'], reviewer)
        record = history[-1] if history else None
        if record and record['decision'] == 'approved':
            source_detail(row['case_id'])  # Revalidate source and blinding before release.
            approved.append(record)
    if not approved:
        raise HTTPException(409, 'Approve at least one corrected case before exporting annotations')
    csv_buffer = io.StringIO(newline='')
    writer = csv.writer(csv_buffer)
    writer.writerow(['case_id', 'record_id', 'image_sha256', 'partition', 'annotation_id', 'label', 'state', 'tooth_fdi', 'surface', 'vertex_index', 'x', 'y', 'note'])
    for r in approved:
        for a in r['annotations']:
            for index, point in enumerate(a['points'] or [(None, None)]):
                writer.writerow([r['case_id'], r['record_id'], r['image_hash'], 'Training', a['annotation_id'], a['label'], a['state'], '|'.join(a['tooth_ids']), a['surface'], index if a['points'] else '', *point, a['note']])
    readme = ('Expert-approved assisted structural corrections\n\n'
              'Coordinates use original image pixels. Non-visible states contain no coordinates.\n'
              'Only the latest approved version of each Training case is included. Source images are not copied.\n'
              'Source proposals are not live model predictions; comparison values are edit distances, not model accuracy.\n'
              'Clinical evidence is user-entered and UNVERIFIED. It is not included as disease/severity training targets.\n'
              'Observed same-site CAL differences are not progression forecasts. Grade is not a forecast target.\n'
              'No model was trained. Before training: audit target correspondence, patient grouping and frozen splits,\n'
              'select a reproducible training recipe, preserve the baseline, and use independent evaluation data.\n')
    package = {'batch_id': data['batch_id'], 'schema_version': 1, 'reviewer': reviewer,
               'created_at': datetime.now(timezone.utc).isoformat(), 'approved_cases': len(approved),
               'training_authorized': False, 'entries': []}
    for r in approved:
        path, _ = dataset.source(dataset.entry(r['case_id']))
        package['entries'].append({'case_id': r['case_id'], 'record_id': r['record_id'], 'image_sha256': r['image_hash'],
                                   'source_annotation_sha256': r['annotation_hash'], 'image_path': path.relative_to(ROOT).as_posix(),
                                   'partition': 'Training', 'width': batch_entry(r['case_id'])['width'], 'height': batch_entry(r['case_id'])['height']})
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json', json.dumps(package, indent=2))
        archive.writestr('annotations.jsonl', '\n'.join(json.dumps({k: r[k] for k in ('record_id', 'case_id', 'image_hash', 'annotation_hash', 'source_partition', 'review_mode', 'coordinate_space', 'annotations', 'source_annotations', 'comparison')}) for r in approved))
        archive.writestr('annotations.csv', csv_buffer.getvalue())
        archive.writestr('clinical_evidence_UNVERIFIED.jsonl', '\n'.join(json.dumps({'case_id': r['case_id'], 'record_id': r['record_id'], 'clinical': r['clinical'], 'status': r['clinical_evidence_status']}) for r in approved))
        archive.writestr('readiness.json', json.dumps(data['readiness'], indent=2))
        archive.writestr('README.txt', readme)
    return Response(output.getvalue(), media_type='application/zip', headers={'Content-Disposition': f'attachment; filename="expert-corrections-{reviewer}.zip"'})
