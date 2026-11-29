"""Prepare manifest or import it through the existing authenticated study API."""
import argparse
import json
from pathlib import Path

from app.historical_expert_pilot import prepare, PURPOSE
from app import expert_validation_store as store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'launch'])
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--account', default='researcher-01', help='Local researcher account code')
    parser.add_argument('--study-config', type=Path)
    parser.add_argument('--privacy-and-protocol-checked', action='store_true')
    parser.add_argument('--api', default='http://127.0.0.1:8000/api/expert-validation')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.action == 'prepare':
        result = prepare(root)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open('x', encoding='utf-8') as handle:
            json.dump(result, handle, indent=2)
        print(json.dumps({k: result[k] for k in ['eligible_counts', 'unique_images', 'expected_review_assignments', 'shortfall', 'issues']}))
        return
    if not args.study_config or not args.privacy_and_protocol_checked:
        parser.error('Launch requires an approved study config and explicit operator privacy/protocol verification')
    manifest = json.loads(args.manifest.read_text())
    # Reaudit prior to any mutation. Changed sources/duplicates require a new reviewed manifest.
    if manifest != prepare(root, manifest['protocol_version']):
        parser.error('Manifest differs from current source audit; prepare and review a new manifest')
    config = json.loads(args.study_config.read_text())
    if config['purpose'] != PURPOSE or len(set(config['reviewers'])) != 2 or not config['protocol'].get('require_adjudication_before_scoring') or config['protocol']['version'] != manifest['protocol_version']:
        parser.error('Pilot requires historical purpose, two reviewers, matching protocol version and mandatory adjudication')
    import httpx
    identity = args.account
    with httpx.Client(base_url=args.api + '/', headers={'Authorization': 'Local ' + identity}, timeout=300) as client:
        response = client.post('studies', json=config); response.raise_for_status()
        study = response.json(); sid = study['study_id']
        receipt = {'study_id': sid, 'checkpoint_identities': study['checkpoint_identities'], 'cases': [], 'errors': []}
        receipt_path = args.manifest.with_name(args.manifest.stem + '-' + sid + '-receipt.json')
        try:
            for row in manifest['selected']:
                keys = ('pilot_case_id', 'dataset_code', 'source_image_code', 'split', 'original_partition', 'known_exposure_history', 'selection_criteria', 'patient_group', 'eligibility', 'provenance_reference')
                metadata = {k: row[k] for k in keys}
                metadata.update(privacy_checked=True, never_used_for_development=False, exclusion_reason='')
                raw = (root / row['source_path']).read_bytes()
                if store.digest(raw) != row['source_sha256']:
                    raise ValueError('Source changed during import')
                response = client.post(f'studies/{sid}/cases', data={'metadata': json.dumps(metadata)}, files={'image': ('radiograph', raw)})
                response.raise_for_status()
                receipt['cases'].append({'pilot_case_id': row['pilot_case_id'], 'case_id': response.json()['case_id']})
        except Exception as error:
            receipt['errors'].append(str(error))
            raise
        finally:
            with receipt_path.open('x', encoding='utf-8') as handle:
                json.dump(receipt, handle, indent=2)
            print(f'Study {sid}: {len(receipt["cases"])} cases imported. Receipt: {receipt_path}')


if __name__ == '__main__':
    main()
