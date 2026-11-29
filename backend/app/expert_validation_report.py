"""Traceable evaluation from frozen predictions and eligible expert versions."""
import base64
from collections import Counter, defaultdict
from itertools import combinations
import json

import cv2
import numpy as np

from app import expert_validation_store as store, expert_validation_metrics as metrics
from app.perio_kpt_landmarks.geometry import calculate_rbl
from app.expert_validation_schema import QUESTIONNAIRE_ITEMS


def _point(mark):
    return mark['point'] if mark and mark.get('state') == 'visible' else None


def _model_point(mark):
    return [mark['x'], mark['y']] if mark and mark.get('confidence', 0) >= .45 else None


def _rbl(cej, crest, apex, surface):
    if not all(p is not None for p in (cej, crest, apex)):
        return None
    return calculate_rbl([cej, crest, apex], surface, indices=(0, 1, 2)).get('rbl_percent')


def expert_disagreements(study_id, case_id):
    reviews = store.submitted(study_id, case_id)
    rows = []
    for (left, a), (right, b) in combinations(reviews.items(), 2):
        def index(review):
            return {(t['fdi'], s['surface']): s for t in review['assessment']['teeth'] if t['fdi'] for s in t['surfaces']}
        aa, bb = index(a), index(b)
        for key in sorted(set(aa) | set(bb)):
            for field in ('finding', 'pattern', 'severity', 'cej', 'crest'):
                x, y = aa.get(key, {}).get(field), bb.get(key, {}).get(field)
                if field in {'cej', 'crest'}:
                    x = {k: x[k] for k in ('state', 'point')} if x else None
                    y = {k: y[k] for k in ('state', 'point')} if y else None
                if x != y:
                    rows.append({'case_id': case_id, 'tooth_fdi': key[0], 'surface': key[1], 'component': field,
                                 'reviewers': [left, right], 'review_ids': [a['record_id'], b['record_id']],
                                 'ratings': [x, y], 'category': 'expert_disagreement',
                                 'adjudication_id': (store.latest(study_id, 'adjudication', case_id) or {}).get('record_id')})
    return rows


def comparison_rows(study_id, case_id):
    if store.scoring_blockers(study_id):
        return []
    reference = store.reference(study_id, case_id)
    prediction = store.latest(study_id, 'prediction', case_id)
    match = store.latest(study_id, 'matching', case_id)
    case = store.case(study_id, case_id)
    calibration = store.latest(study_id, 'calibration', case_id)
    if not reference:
        return []
    linked = bool(match and prediction and match['reference_id'] == reference['record_id'] and match['prediction_id'] == prediction['record_id'])
    mapping = {m['tooth_key']: m for m in match['matches']} if linked else {}
    instances = {i['instance_id']: i for i in prediction['output']['segmentation']['instances']} if prediction else {}
    landmark_instances = {i['instance_id']: i for i in (prediction['output'].get('landmarks') or {}).get('instances', [])} if prediction else {}
    rows = []
    for tooth in reference['assessment']['teeth']:
        link = mapping.get(tooth['tooth_key']); instance = instances.get(link['instance_id']) if link else None
        points = {p['type']: p for p in landmark_instances.get(link['instance_id'], {}).get('landmarks', [])} if link else {}
        base = {'case_id': case_id, 'tooth_key': tooth['tooth_key'], 'tooth_fdi': tooth['fdi'],
                'reference_id': reference['record_id'], 'prediction_id': prediction['record_id'] if prediction else None,
                'matching_id': match['record_id'] if linked else None, 'adjudication_status': 'adjudicated' if reference['kind'] == 'adjudication' else 'primary_expert_reference',
                'instance_id': link['instance_id'] if link else None, 'patient_group': case['patient_group']}
        def add(component, expert, model, surface=None, reason=None, **extra):
            rows.append({**base, 'surface': surface, 'component': component, 'expert_reference': expert,
                         'model_prediction': model, 'exclusion_reason': reason, **extra})
        # Explicit correspondence does not measure FDI detection accuracy.
        add('tooth_identity', tooth['fdi'], None, reason='Model does not predict FDI identity')
        if tooth['mask_polygon'] and instance:
            reference_mask = np.zeros((case['height'], case['width']), dtype=np.uint8)
            cv2.fillPoly(reference_mask, [np.rint(tooth['mask_polygon']).astype(np.int32)], 1)
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(instance['mask_url'].split(',', 1)[1]), np.uint8), cv2.IMREAD_UNCHANGED)
            predicted_mask = decoded[:, :, 3] > 0 if decoded.ndim == 3 and decoded.shape[2] == 4 else decoded > 0
            score = metrics.overlap(reference_mask, predicted_mask)
            add('mask', 'expert_polygon', 'frozen_model_mask', **score)
        else:
            add('mask', 'expert_polygon' if tooth['mask_polygon'] else None, 'model_mask' if instance else None,
                reason='Requires a blind reference tooth mask and documented model correspondence')
        roots = {r['root_id']: r['apex'] for r in tooth['roots']}
        for surface in tooth['surfaces']:
            side = surface['surface']; suffix = 'm' if side == 'mesial' else 'd'
            for field in ('finding', 'pattern', 'severity'):
                add(field, surface[field], None, side, 'No supported model target with this protocol/definition')
            reference_points = [_point(surface['cej']), _point(surface['crest']), _point(roots.get(surface['root_id']))]
            model_root = link['root_landmark_map'].get(surface['root_id']) if link else None
            model_points = [_model_point(points.get('CEJ-' + suffix)), _model_point(points.get('BL-' + suffix)), _model_point(points.get(model_root))]
            for name, expert, model in zip(('cej', 'crest', 'apex'), reference_points, model_points, strict=True):
                reason = None if expert is not None and model is not None else 'Missing/non-visible/uncertain landmark or unconfirmed tooth/root correspondence'
                add('landmark_' + name, expert, model, side, reason,
                    error_px=float(np.linalg.norm(np.array(expert)-np.array(model))) if reason is None else None,
                    error_mm=float(np.linalg.norm((np.array(expert)-np.array(model))*np.array([calibration['mm_per_pixel_x'], calibration['mm_per_pixel_y']]))) if reason is None and calibration else None,
                    calibration_id=calibration['record_id'] if calibration else None)
            expert_rbl = _rbl(*reference_points, side); model_rbl = _rbl(*model_points, side)
            add('rbl', expert_rbl, model_rbl, side,
                None if expert_rbl is not None and model_rbl is not None else 'Requires compatible visible CEJ/crest/root apex and valid geometry',
                unit='percentage_points', definition='100 * Euclidean(CEJ, crest) / Euclidean(CEJ, selected root apex)')
    matched_ids = {m['instance_id'] for m in mapping.values()}
    for instance_id in set(instances)-matched_ids:
        rows.append({'case_id': case_id, 'tooth_key': None, 'tooth_fdi': None, 'surface': None,
                     'component': 'unmatched_model_instance', 'expert_reference': None, 'model_prediction': instance_id,
                     'reference_id': reference['record_id'], 'prediction_id': prediction['record_id'],
                     'exclusion_reason': 'No documented reference correspondence; not scored as a true negative'})
    return rows


def build_report(study_id):
    value = store.study(study_id); cases = store.case_rows(study_id)
    blockers = store.scoring_blockers(study_id)
    included = []; excluded = []; comparisons = []; uncertainty = Counter(); agreement = defaultdict(list); panels = defaultdict(list)
    references = []; patient_groups = set(); all_known = True
    unknown_fdi_surfaces = 0; panel_candidates = 0; panel_missing = 0
    for case in cases:
        reasons = store.eligibility(value, case)
        if not store.ready(study_id, case['case_id']):
            reasons.append('Assigned blind reviews incomplete')
        try:
            store.image_path(study_id, case)
        except Exception:
            reasons.append('Frozen source missing or changed')
        reference = store.reference(study_id, case['case_id']) if not reasons else None
        if reference and (reference['assessment']['quality'] == 'unusable' or reference['assessment']['assessability'] == 'not_assessable'):
            reasons.append('Reference marks image unusable or not assessable')
        if reasons:
            excluded.append({'case_id': case['case_id'], 'reasons': reasons})
            continue
        included.append(case['case_id']); references.append({'case_id': case['case_id'], 'record_id': reference['record_id']})
        if case['patient_group']:
            patient_groups.add(case['patient_group'])
        else:
            all_known = False
        reviews = store.submitted(study_id, case['case_id'])
        unknown_fdi_surfaces += sum(len(t['surfaces']) for r in reviews.values() for t in r['assessment']['teeth'] if not t['fdi'])
        observed_keys = [{(t['fdi'], s['surface']) for t in r['assessment']['teeth'] if t['fdi'] for s in t['surfaces']} for r in reviews.values()]
        union = set.union(*observed_keys) if observed_keys else set()
        common = set.intersection(*observed_keys) if observed_keys else set()
        panel_candidates += len(union); panel_missing += len(union)-len(common)
        for field, labels in [('finding', ['absent', 'present']), ('pattern', ['horizontal', 'angular']), ('severity', value['protocol']['severity_categories'])]:
            pair_rows, complete = metrics.paired_agreement(reviews, field, labels)
            for pair in pair_rows:
                agreement[(field, *pair['reviewers'])].extend(pair['observations'])
            panels[field].extend(complete)
        for tooth in reference['assessment']['teeth']:
            for surface in tooth['surfaces']:
                for field in ('finding', 'pattern', 'severity'):
                    if surface[field] in {'uncertain', 'not_assessable', 'indeterminate'}:
                        uncertainty[field + ':' + surface[field]] += 1
        comparisons.extend(comparison_rows(study_id, case['case_id']))
    agreements = []
    label_sets = {'finding': ['absent', 'present'], 'pattern': ['horizontal', 'angular'], 'severity': value['protocol']['severity_categories']}
    for (field, a, b), pairs in agreement.items():
        agreements.append({'component': field, 'reviewers': [a, b], **metrics.classification([p[0] for p in pairs], [p[1] for p in pairs], label_sets[field], 'present' if field == 'finding' else None),
                           'unit': 'FDI tooth-surface pairs', 'confidence_interval': None,
                           'ci_reason': 'Kappa CI not estimated; paired tooth surfaces are clustered within cases/patients'})
    quantitative = {}
    for component in ('rbl', 'landmark_cej', 'landmark_crest', 'landmark_apex', 'mask'):
        attempted = [r for r in comparisons if r['component'] == component]
        usable = [r for r in attempted if r['exclusion_reason'] is None]
        if component == 'rbl':
            summary = metrics.continuous([r['expert_reference'] for r in usable], [r['model_prediction'] for r in usable])
            errors = [abs(r['expert_reference']-r['model_prediction']) for r in usable]
            summary.update(unit='percentage_points', mae_ci=metrics.cluster_interval(errors, [r['patient_group'] for r in usable]))
        elif component == 'mask':
            summary = {'n': len(usable), 'mean_dice': float(np.mean([r['dice'] for r in usable])) if usable else None,
                       'mean_iou': float(np.mean([r['iou'] for r in usable])) if usable else None,
                       'unit': 'explicitly matched tooth masks', 'dice_ci': metrics.cluster_interval([r['dice'] for r in usable], [r['patient_group'] for r in usable])}
        else:
            summary = metrics.landmark_error([r['expert_reference'] for r in usable], [r['model_prediction'] for r in usable])
            calibrated = [r['error_mm'] for r in usable if r['error_mm'] is not None]
            summary['mean_error_mm'] = float(np.mean(calibrated)) if calibrated else None
            summary.update(unit='surface-landmark pairs in original-image pixels',
                           mean_error_ci=metrics.cluster_interval([r['error_px'] for r in usable], [r['patient_group'] for r in usable]),
                           calibrated_n=len(calibrated), calibration_excluded=len(usable)-len(calibrated),
                           calibration_status='Operator-recorded expert-verified calibration' if calibrated else 'NOT AVAILABLE: no validated image calibration recorded')
        summary.update(attempted=len(attempted), excluded=len(attempted)-len(usable),
                       exclusion_reasons=dict(Counter(r['exclusion_reason'] for r in attempted if r['exclusion_reason'])))
        quantitative[component] = summary
    questionnaires = {}
    for row in store.events(study_id, 'questionnaire'):
        questionnaires[row['created_by']] = row
    questionnaire_summary = {}
    for item in map(str, range(1, 10)):
        ratings = [r['ratings'][item] for r in questionnaires.values() if r['ratings'][item] is not None]
        questionnaire_summary[item] = {'statement': QUESTIONNAIRE_ITEMS[int(item)-1], 'n': len(ratings), 'not_applicable': len(questionnaires)-len(ratings), 'counts': dict(Counter(ratings)), 'median': float(np.median(ratings)) if ratings else None}
    return {'schema_version': 1, 'study_id': study_id, 'study_version': 1, 'generated_at': store.now(),
            'purpose': value['purpose'], 'clinical_validation': False, 'patient_independence': 'UNVERIFIED',
            'evaluation_label': ('Workload-based historical-image expert-reference pilot; not statistically powered or independent final validation'
                                 if value['purpose'] == 'historical_image_expert_reference_review' else value['purpose']),
            'scoring_status': 'BLOCKED' if blockers else 'AVAILABLE_FOR_COMPATIBLE_ANNOTATIONS',
            'scoring_blockers': blockers,
            'dataset_counts': dict(Counter(c['dataset_code'] for c in cases)),
            'source_provenance': [{k: c.get(k) for k in ('case_id', 'pilot_case_id', 'dataset_code', 'source_image_code', 'split', 'original_partition', 'source_sha256', 'pixel_sha256', 'provenance_reference', 'known_exposure_history', 'exposure_screen')} for c in cases],
            'denominators': {'total_cases': len(cases), 'eligible_reviewed_cases': len(included), 'excluded_cases': len(excluded),
                             'unique_images': len({c['pixel_sha256'] for c in cases}),
                             'expected_review_assignments': len(cases) * len(value['reviewers']),
                             'submitted_review_assignments': sum(len(store.submitted(study_id, c['case_id'])) for c in cases),
                             'incomplete_cases': sum(not store.ready(study_id, c['case_id']) for c in cases),
                             'adjudicated_cases': sum(store.latest(study_id, 'adjudication', c['case_id']) is not None for c in cases),
                             'unassessable_cases': sum((store.reference(study_id, c['case_id']) or {}).get('assessment', {}).get('assessability') == 'not_assessable' for c in cases),
                             'unresolved_eligibility_cases': sum(c['eligibility'] == 'unresolved' for c in cases),
                             'unresolved_discrepancies': sum(r['status'] == 'unresolved' for c in cases for r in {d['discrepancy_id']: d for d in store.events(study_id, 'discrepancy', c['case_id'])}.values()),
                             'cases_with_predictions': sum(store.latest(study_id, 'prediction', c) is not None for c in included),
                             'known_patient_groups': len(patient_groups), 'all_patient_groups_available': all_known if included else False},
            'reference_policy': ('Adjudication required for all eligible cases before model scoring. Primary reviewer is provisional for comparison only.' if value['protocol'].get('require_adjudication_before_scoring') else 'Latest adjudication if supplied; otherwise protocol-specified primary reviewer. Original independent ratings retained; no majority vote.'),
            'reference_versions': references, 'model': value['checkpoint_identities'], 'protocol': value['protocol'],
            'evaluation_configuration': {'uncertain_labels': 'excluded from categorical scores and counted', 'categorical_pairing': 'confirmed FDI + surface',
                                         'geometric_pairing': 'versioned explicit tooth/root correspondence', 'confidence_threshold': .45,
                                         'bootstrap_seed': 2026, 'bootstrap_resamples': 1000, 'observation_unit': 'tooth surface / landmark / matched mask; never independent patients'},
            'ai_vs_expert': {'categorical': {field: {'status': 'NOT AVAILABLE', 'n': 0, 'excluded': sum(r['component'] == field for r in comparisons),
                                                    'reason': 'Selected frozen model does not produce a validated compatible categorical target'} for field in ('finding', 'pattern', 'severity')},
                             'quantitative': quantitative, 'unmatched_model_instances': sum(r['component'] == 'unmatched_model_instance' for r in comparisons),
                             'mask_scope': 'Matched-mask overlap only; not detection AP, lesion segmentation or disease accuracy'},
            'inter_expert': {'status': 'NOT ESTIMABLE: single reviewer' if len(value['reviewers']) < 2 else 'Computed only from eligible paired ratings',
                             'unknown_fdi_surface_observations_excluded': unknown_fdi_surfaces,
                             'pairwise': agreements, 'multi_rater': {field: {**metrics.fleiss([r for r in panel if all(x in label_sets[field] for x in r)], label_sets[field]),
                                 'candidate_units': panel_candidates, 'incomplete_panels': panel_missing,
                                 'excluded': panel_missing + sum(any(x not in label_sets[field] for x in r) for r in panel)} for field, panel in panels.items()}},
            'expert_disagreement_count': sum(len(expert_disagreements(study_id, c)) for c in included),
            'progression': {'status': 'NOT AVAILABLE', 'predictive_accuracy': None, 'clinically_validated': False,
                            'reason': 'No frozen progression model and verified subsequent examinations in this study. Simulated plausibility is not predictive accuracy.'},
            'questionnaire': {'respondents': len(questionnaires), 'items': questionnaire_summary, 'diagnostic_accuracy_evidence': False},
            'exclusions_and_uncertainty': {'cases': excluded, 'reference_surface_states': dict(uncertainty)},
            'limitations': ['Descriptive research evaluation; not clinical diagnosis, staging or treatment advice.',
                           'Exact pixel screening does not exclude transformed duplicates or establish patient independence.',
                           'CIs require known patient grouping and remain conditional on correct grouping; small studies may be unstable.',
                           'Experimental direct RBL regression/categories are displayed separately; only compatible landmark geometry is scored.',
                           'Unknown FDI identities cannot enter inter-expert surface agreement.']}


def readable_report(report):
    counts = report['denominators']
    return ('# Expert validation research report\n\n'
            f"Study: {report['study_id']} (version {report['study_version']})\n\n"
            f"Generated: {report['generated_at']}\n\n"
            f"Purpose: {report['purpose']}. Patient independence: UNVERIFIED. Clinical validation: false.\n\n"
            f"Cases: {counts['total_cases']} total; {counts['eligible_reviewed_cases']} eligible and reviewed; {counts['excluded_cases']} excluded.\n\n"
            + report['reference_policy'] + '\n\n'
            + '## Metrics and denominators\n\n```json\n' + json.dumps(report, indent=2, allow_nan=False) + '\n```\n')
