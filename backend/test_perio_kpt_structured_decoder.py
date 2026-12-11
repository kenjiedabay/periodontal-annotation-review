import json
from pathlib import Path
import numpy as np,torch
from app.perio_kpt_landmarks.structured_decoder import (COVERAGE_CANDIDATES_V2,
                                                         StructuredDecoderConfig,
                                                         decode_structured)

ROOT=Path(__file__).resolve().parents[1]

def test_structured_decoder_selects_distinct_pairs_without_fixed_orientation():
    probability=torch.zeros((2,11,32,32));valid=torch.ones((2,32,32))
    for item,flip in ((0,False),(1,True)):
        left,right=(8,24) if not flip else (24,8)
        for channel,y in ((0,5),(1,10),(2,25)):probability[item,channel,y,left]=.9
        for channel,y in ((3,5),(4,10),(5,25)):probability[item,channel,y,right]=.9
        probability[item,6,25,16]=.9
    result=decode_structured(probability,valid,torch.tensor([1,1]))
    assert all(x['status'] in {'acceptable','uncertain'} for x in result)
    for item in range(2):
        for a,b in ((0,3),(1,4),(2,5)):assert np.linalg.norm(result[item]['points'][a]-result[item]['points'][b])>=5

def test_experiment_report_rejects_decoder_promotion():
    report=json.loads((ROOT/'artifacts/perio-kpt-landmarks/gate3/structured_decoder_experiment_v1/report.json').read_text())
    assert report['scope'].startswith('inference only')
    assert not report['decision']['v1_epoch12']['accept']
    assert not report['decision']['v21_tiny']['accept']


def test_coverage_candidates_are_explicit_and_preserve_separation():
    probability=torch.zeros((1,11,32,32));valid=torch.ones((1,32,32))
    for channel,y,x in ((0,5,8),(1,10,8),(2,25,8),(3,5,24),(4,10,24),(5,25,24),(6,25,16)):
        probability[0,channel,y,x]=.9
    for config in COVERAGE_CANDIDATES_V2.values():
        result=decode_structured(probability,valid,torch.tensor([1]),config=config)[0]
        assert result['config']==config.as_dict()
        assert result['status'] in {'acceptable','uncertain'}
        assert np.linalg.norm(result['points'][0]-result['points'][3]) >= config.minimum_pair_separation_px


def test_invalid_decoder_config_is_rejected():
    probability=torch.zeros((1,11,8,8));valid=torch.ones((1,8,8))
    try:
        decode_structured(probability,valid,torch.tensor([1]),config=StructuredDecoderConfig(top_k=0))
    except ValueError as error:
        assert 'positive' in str(error)
    else:
        raise AssertionError('invalid decoder configuration was accepted')
