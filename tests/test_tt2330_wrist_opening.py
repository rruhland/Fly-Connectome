import sys
from pathlib import Path
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2331_wrist_witness as W
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)
T = W.T


def test_serve_credit():
    feed = dict(kind='legal_return',side=1,step=31)
    receive = dict(kind='legal_return',side=-1,step=72)
    win = dict(kind='legal_return',side=1,step=116)
    assert T.first_reply([feed]) is None
    assert T.first_reply([feed,receive,dict(kind='point')]) is None
    assert T.first_reply([feed,receive,win])==win
    for i in range(8):
        for role in T.ROLES:
            g = _read(T.source(i,role))
            assert (T.first_reply(g['points'][0]['events']) is not None)==(g['returns']>0)


def test_probes_are_bounded():
    z = np.random.default_rng(788).normal(size=(20,10))
    z[0] = 0
    tape = np.full((32,5),.8)
    u = T.perturb(tape,z)
    assert u.shape==(20,32,5) and np.max(abs(u))<=.8
    np.testing.assert_array_equal(tape,u[0])
    np.testing.assert_array_equal(u[:,17:],np.full((20,15,5),.8))


def test_native_wrist_teacher():
    s = W.report()
    assert s==_read(W.ROOT/'summary.json')
    assert s['verified']==22 and s['commands']==2952 and s['max_error']<1.e-9
    assert s['passed']==dict(earlier=True,recorded=False)
    assert all(_hash(Path(k))==h for k,h in s['pins'].items())
    for role in T.ROLES:
        assert s['common']['earlier'][role]==dict(paid=2,robust=1)
        assert s['common']['recorded'][role]==dict(paid=1,robust=0)


def test_direct_wrist_transfer():
    from scripts.experimental import tt2333_direct_witness as D
    s = D.report()
    assert s==_read(D.ROOT/'verified.json')
    assert all(_hash(Path(k))==h for k,h in s['pins'].items())
    assert not s['passed'] and s['verified']==16 and s['exact']==[0,1,2,3,5,6,7]
    assert s['paired']['retained']['low']==3 and s['paired']['common134']['low']==5
    assert s['paired']['retained']['original']==s['paired']['common134']['original']==3
