"""Read-only, annotation-free study progress. Never releases blind records."""
from app import expert_validation_store as store


def progress(study_id, user):
    value = store.access(study_id, user)
    cases = store.case_rows(study_id)
    counts = dict(unique_images=len({c['pixel_sha256'] for c in cases}),
                  expected_assignments=len(cases)*len(value['reviewers']), submitted_assignments=0,
                  completed_review_cases=0, own_submitted=0, eligible_cases=0, excluded_cases=0,
                  unresolved_cases=0, unassessable_cases=0, awaiting_adjudication=0,
                  adjudicated_cases=0, predictions=0, missing_predictions=0,
                  stale_correspondence=0, missing_correspondence=0, unresolved_discrepancies=0)
    rows = []
    for case in cases:
        cid = case['case_id']; reviews = store.submitted(study_id, cid)
        ready = store.ready(study_id, cid)
        counts['submitted_assignments'] += len(reviews)
        counts['own_submitted'] += user['code'] in reviews
        counts['completed_review_cases'] += ready
        exclusions = store.eligibility(value, case)
        try:
            store.image_path(study_id, case)
        except Exception:
            exclusions.append('Frozen source missing or changed')
        counts['excluded_cases'] += case['eligibility'] == 'excluded'
        counts['unresolved_cases'] += bool(exclusions) and case['eligibility'] != 'excluded'
        counts['eligible_cases'] += not exclusions
        # No cross-review contents or model values are returned, even after completion.
        adj = store.latest(study_id, 'adjudication', cid) if ready else None
        prediction = store.latest(study_id, 'prediction', cid) if ready else None
        reference = store.reference(study_id, cid) if ready else None
        match = store.latest(study_id, 'matching', cid) if ready else None
        unassessable = bool(reference and (reference['assessment']['quality'] == 'unusable' or reference['assessment']['assessability'] == 'not_assessable'))
        counts['unassessable_cases'] += unassessable
        disputes = {r['discrepancy_id']: r for r in store.events(study_id, 'discrepancy', cid)} if ready else {}
        unresolved = sum(r['status'] == 'unresolved' for r in disputes.values())
        counts['unresolved_discrepancies'] += unresolved
        counts['adjudicated_cases'] += adj is not None
        counts['awaiting_adjudication'] += not exclusions and adj is None
        counts['predictions'] += prediction is not None
        stale = bool(match and reference and prediction and
                     (match['reference_id'] != reference['record_id'] or match['prediction_id'] != prediction['record_id']))
        if not exclusions and not unassessable:
            counts['missing_predictions'] += prediction is None
            counts['stale_correspondence'] += stale
            counts['missing_correspondence'] += prediction is not None and match is None
        rows.append({'case_id': cid, 'reviews_complete': ready, 'prediction_recorded': prediction is not None,
                     'adjudicated': adj is not None, 'unassessable': unassessable,
                     'correspondence_stale': stale, 'unresolved_discrepancies': unresolved,
                     'released': bool(store.events(study_id, 'release', cid))})
    blockers = store.scoring_blockers(study_id)
    protocol_allows = not blockers
    if not cases:
        message = 'Register eligible cases to begin. No evaluation data are available.'
    elif blockers:
        reasons = {r for b in blockers for r in b['reasons']}
        if 'Assigned blind reviews incomplete' in reasons:
            message = 'Waiting for independent reviews.'
        elif 'Required adjudication incomplete' in reasons:
            message = 'Reviews submitted; adjudication is still required.'
        else:
            message = 'Adjudication incomplete: resolve the outstanding discrepancies.'
    elif counts['stale_correspondence']:
        message = 'Reference changed; tooth/root correspondence must be reconfirmed.'
    elif not counts['eligible_cases']:
        message = 'No eligible cases. Resolve eligibility or document exclusions.'
    elif counts['missing_predictions']:
        message = 'Protocol permits scoring; frozen predictions are still missing for some cases.'
    elif counts['missing_correspondence']:
        message = 'Protocol permits scoring; document tooth/root correspondence for compatible measurements.'
    else:
        message = 'Ready for scoring under the configured protocol. Only compatible annotations contribute metrics.'
    return {'counts': counts, 'cases': rows, 'protocol_allows_scoring': protocol_allows,
            'scoring_blockers': blockers, 'scoring_message': message,
            'has_evaluation_cases': counts['eligible_cases'] > 0,
            'generated_at': store.now(), 'read_only': True}
