import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/perio-kpt-landmarks/gate3/v21_failure_analysis_v1'

def test_distal_review_bundle_is_blinded_and_source_preserved():
    report=json.loads((OUT/'failure_analysis.json').read_text())
    assert report['interpretation']['source_labels_modified'] is False
    assert len(report['remaining_collapses'])==1
    reviewer=OUT/'expert_review_package/reviewer_bundle'
    public='\n'.join(path.read_text(errors='ignore') for path in reviewer.glob('*') if path.suffix in {'.csv','.md'})
    assert 'Image148' not in public and 'object-4' not in public
    key=json.loads((OUT/'expert_review_package/analyst_only/blinding_key.json').read_text())
    assert len(key)==report['affected_review_cases']==4
    assert len(list((reviewer/'images').glob('DISTAL-*.png')))==4
