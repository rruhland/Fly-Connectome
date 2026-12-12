from pathlib import Path
import sys
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,_limit))
from scripts.experimental import tt2000_height_memory as H
sys.setrecursionlimit(_limit)


def test_consecutive_awards_and_causal_correction():
    plan = _read(H.PLAN)
    assert all(_hash(Path(k))==v for k,v in plan['pins'].items())
    assert plan['wrist']==H.W.response()[0]
    s = _read(H.ROOT/'summary.json')
    assert s==H.report()
    assert s['pairs']==28 and s['passed']
    assert [r['motor']['count'] for r in s['rows']]==[4,14,14,14]
    assert [s['stats'][k]['ten'] for k in H.ROLES]==[3,3,4,1]
    assert _read(H.ROOT/'R-motor.json.gz')['trial']['score']==10
    for r in s['rows']:
        assert r['motor']['rises'][0]==r['static']['rises'][0]
        assert r['static']['first_difference']>r['motor']['history'][0]['tick']
        assert r['static']['final']['e']==plan['wrist']
        assert r['motor']['final']['e']==r['motor']['history'][-1]['estimate']
