"""Read-only source audit and deterministic historical pilot selection."""
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import expert_validation_store as store

PURPOSE = 'historical_image_expert_reference_review'
KPT = 'artifacts/perio-kpt-landmarks/gate1/five_fold_manifest.json'
DENPAR = 'artifacts/denpar-leakage-remediation-v2/denpar_clean_historical_test_manifest.json'
CRITERIA = 'All verified Perio-KPT holdout images; first 12 verified DenPAR historical Testing images ordered by SHA256(pilot-v1 + stable source ID). No model-performance selection; not representative or category-stratified.'


def prepare(root: Path, protocol_version='historical-pilot-v1'):
    manifests = {}; issues = []; candidates = []
    for dataset, relative in [('perio_kpt', KPT), ('denpar', DENPAR)]:
        path = root / relative
        if not path.is_file():
            issues.append({'dataset': dataset, 'reason': 'Missing source manifest', 'source': relative})
            continue
        raw = path.read_bytes(); data = json.loads(raw)
        manifests[relative] = store.digest(raw)
        entries = [r for r in data['sources'] if r['partition'] == 'holdout'] if dataset == 'perio_kpt' else data['entries']
        if dataset == 'perio_kpt':
            present = {r['image_id'] for r in entries}
            for missing in sorted(set(data['holdout_image_ids']) - present):
                issues.append({'dataset': dataset, 'source': missing, 'reason': 'Holdout ID missing from source records'})
        for row in entries:
            source = row['image_path'] if dataset == 'perio_kpt' else row['source_path']
            identifier = row['image_id'] if dataset == 'perio_kpt' else row['stable_image_id']
            expected = row['image_sha256'] if dataset == 'perio_kpt' else row['file_sha256']
            split = 'holdout' if dataset == 'perio_kpt' else row['official_partition']
            candidates.append((dataset, identifier, source, expected, split))
    candidates.sort(key=lambda r: (r[0] != 'perio_kpt', hashlib.sha256(('pilot-v1' + r[1]).encode()).hexdigest()))
    selected = []; seen = {}; counts = {'perio_kpt': 0, 'denpar': 0}
    registered = {r['pixel_sha256'] for r in store.other_cases()}
    for dataset, identifier, source, expected, split in candidates:
        try:
            path = (root / source).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError('Source outside project')
            raw = path.read_bytes()
            if store.digest(raw) != expected:
                raise ValueError('Source hash differs from frozen manifest')
            with Image.open(io.BytesIO(raw)) as probe:
                if probe.mode not in {'L', 'RGB'} or probe.format not in {'PNG', 'JPEG'} or probe.width * probe.height > 25_000_000 or len(raw) > 30*1024*1024:
                    raise ValueError('Unsupported study image format or size')
                probe.verify()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError('Unreadable image')
            pixel = store.pixel_hash(image)
            if pixel in seen or pixel in registered:
                raise ValueError('Duplicate pixels in candidate pool or existing study')
            seen[pixel] = identifier
            if counts[dataset] >= {'perio_kpt': 18, 'denpar': 12}[dataset]:
                continue
            counts[dataset] += 1
            selected.append({'pilot_case_id': 'pilot-' + store.digest((dataset + ':' + identifier).encode())[:20],
                'dataset_code': dataset, 'source_image_code': identifier.replace(':', '-'), 'stable_source_id': identifier,
                'source_path': source, 'source_sha256': expected, 'pixel_sha256': pixel, 'split': split,
                'original_partition': 'holdout_test_standard_box' if dataset == 'perio_kpt' else 'Testing',
                'known_exposure_history': ('Existing protected holdout; prior evaluation exposure not established. Conservative local exposure screen treats extracted Perio-KPT as exposed.' if dataset == 'perio_kpt' else 'Historical exposed Testing; prohibited for training, model selection, tuning or pristine final-test claims.'),
                'eligibility': 'eligible', 'eligibility_scope': 'Technical source eligibility only; operator privacy/protocol audit required before import; clinical assessability determined by experts',
                'patient_group': None, 'patient_independence': 'UNVERIFIED', 'protocol_version': protocol_version,
                'selection_criteria': CRITERIA, 'provenance_reference': KPT if dataset == 'perio_kpt' else DENPAR})
        except (OSError, ValueError) as error:
            issues.append({'dataset': dataset, 'source': source, 'reason': str(error)})
    return {'schema_version': 1, 'purpose': PURPOSE, 'protocol_version': protocol_version,
        'evaluation_label': 'Workload-based historical expert-reference pilot; not statistically powered independent validation',
        'source_manifests': manifests, 'selection_criteria': CRITERIA, 'selected': selected, 'issues': issues,
        'eligible_counts': counts, 'unique_images': len(selected), 'expected_reviewers': 2,
        'expected_review_assignments': 2*len(selected), 'shortfall': {k: n-counts[k] for k, n in [('perio_kpt', 18), ('denpar', 12)]},
        'patient_independence': 'UNVERIFIED', 'training_permitted': False,
        'operator_privacy_and_protocol_clearance': 'PENDING',
        'source_label_note': 'Source annotations are not expert truth and are not imported. Known malformed Perio-KPT label rows do not create expert annotations; visibility and geometry must be independently assessed.'}
