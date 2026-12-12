from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(_limit,5000))
from scripts.experimental import tt1972_wrist_stress as S
sys.setrecursionlimit(_limit)
A,T = S.A,S.T


def test_encoder_response_and_relative_motion():
    p = _read(T.PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    w,n,_ = T.learn()
    with np.load(T.MODEL) as data:
        np.testing.assert_allclose(w,data['w'],rtol=0,atol=1.e-13)
    assert n==p['groups']==564
    cam = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    arm = T.Chain(cam,w)
    q = np.array(_read(T.ROOT/'J-motor.json.gz')['history'][0][1][:5])
    np.testing.assert_allclose(arm.pose(q)[0],np.r_[T.P.S.W.CENTER,0,0,1],atol=1.e-12)
    delta = np.array([.3,-.2,.1,.2,.1])*1.e-4
    np.testing.assert_allclose(arm.pose(q+delta)[0]-arm.pose(q)[0],arm.tangent(q)@delta,atol=2.e-9)


def test_chain_commands_and_awards():
    s = _read(T.ROOT/'summary.json')
    assert s==A.report()
    assert [r['motor']['count'] for r in s['rows']]==[13,14,13]
    assert s['stats']['zero']['ten']==2 and s['stats']['motor']['ten']==3


def test_wrist_stress_and_consecutive_counts():
    p = _read(S.PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    s = _read(S.ROOT/'summary.json')
    assert s==S.report()
    assert all(r['motor']['rises'][0]==r['frozen']['rises'][0] for r in s['rows'])
    assert [r['motor']['count'] for r in s['rows']]==[12,14,4,13]
    assert [r['frozen']['count'] for r in s['rows']]==[14,14,14,6]
    assert _read(S.ROOT/'O-motor.json.gz')['trial']['score']==5
