from pathlib import Path
import sys
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2263_control_audit as C, tt2271_low_scores as L
from scripts.experimental import tt2272_low_sensitivity as U
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)

J,B = C.J,L.B


def pins(doc):
    assert all(_hash(Path(k))==v for k,v in doc['pins'].items())


def test_historical_actual_switches():
    pins(_read(J.Z.ROOT/'online/protocol.json'))
    s = _read(J.ROOT/'summary.json')
    pins(s)
    assert s['passed'] and s['summary']['stats']['total']==s['summary']['answered']==25
    assert s['bounce']['deep']==[2,7] and s['bounce']['repeated']==[2,7]
    assert s['bounce']['multi']==[10,19] and s['bounce']['repeats']==[0,0]
    assert len(s['attempts'])==6 and sum(r['verified'] for r in s['attempts'])==384
    assert s['groups']['large_drop']==dict(n=6,won=2,faults=dict(rim=4))
    substitutions = [r for r in s['rows'] if r['substitution']]
    assert len(substitutions)==5
    for r in substitutions:
        assert r['drop']>=1 and r['proof']['bounce_error']<.001
        assert r['family']=='depth' and r['v']['depth']<1.1


def test_feedback_controls():
    for mode in C.C.ROLES:
        pins(_read(C.ROOT/mode/'protocol.json'))
    s = C.report()
    pins(s)
    assert s==_read(C.ROOT/'summary.json') and not s['passed']
    assert s['panels']['online']=={k:v for k,v in _read(J.ROOT/'summary.json').items() if k!='pins'}
    assert s['net']==dict(frozen=0,prior=2,direct=6)
    assert [x['summary']['stats']['total'] for x in s['panels'].values()]==[25,25,22,14]
    assert all(x['summary']['rate']==1 for x in s['panels'].values())


def test_low_response_bank():
    pins(_read(B.PLAN))
    s = B.report()
    assert s==_read(B.ROOT/'effects.json')
    assert s['failed_drop']['n']==4 and s['failed_drop']['covered']==2
    assert s['failed']['n']==11 and s['failed']['older']==6
    assert s['failed']['timing']==2
    w = _read(B.ROOT/'summary.json')['rows']
    with np.load(B.F.BANK) as b,np.load(J.A.A.J.G.U.T.DATA) as d:
        for r in w:
            p = _read(Path(r['f']))['points'][r['point']]
            t = p['windows'][r['leg']]['ticks'][0]
            moves = B.shifts(t,d['limits'],b)
            np.testing.assert_allclose(moves[2],B.F.gesture(t,d['limits'],b,1))
            assert abs(moves).max()<=.8


def test_low_transfer():
    pins(_read(L.T.PLAN))
    s = L.report()
    pins(s)
    assert s==_read(L.SUMMARY) and not s['passed'] and not any(s['credit'].values())
    assert [r['later']['after'] for r in s['stats'].values()]==[19,26,19,20]
    assert [r['challenge']['after'] for r in s['stats'].values()]==[4,2,1,1]


def test_millimetre_reissue():
    pins(_read(U.PLAN))
    s = U.report()
    assert s==_read(U.ROOT/'summary.json')
    assert s['all']['n']==24 and s['drop']['n']==5
    assert [s['all'][k]['live'] for k in ('nominal','early','late')]==[13,8,13]
    assert [s['low'][k]['covered'] for k in ('nominal','early','late')]==[8,3,6]
    assert s['drop']['early']['covered']==1
