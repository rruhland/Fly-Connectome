from pathlib import Path
import sys
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2212_joint_audit as J, tt2216_vertical_audit as R
from scripts.experimental import tt2219_precision_audit as P, tt2221_flat_audit as O
from scripts.experimental import tt2231_authority_audit as A
from scripts.experimental.tt4_transfer_trial import _hash,_read
sys.setrecursionlimit(limit)


def check(path):
    p = _read(path)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


def audit(m):
    s = check(m.ROOT/'summary.json')
    assert m.report()==s
    return s


def test_access():
    v = J.U.V
    check(v.ROOT/'0/protocol.json')
    s = audit(v)
    assert s['correlation']<-.95
    assert s['groups']['wide']['delayed']==[12,5]
    assert s['groups']['central']['access']['65_ramp']==20
    fixed = _read(v.ROOT/'0/summary.json')
    assert len(fixed['rows'])==12 and not fixed['errors']


def test_shared_practice():
    check(J.U.PLAN)
    s = audit(J)
    assert not s['passed']
    assert s['coverage']['count']==sum(s['coverage']['histogram'])==527
    assert s['coverage']['covered']==30 and s['coverage']['best']==5
    assert [s['scores'][k]['held'] for k in J.U.ROLES]==[3,1,1]
    assert [s['scores'][k]['held'] for k in ('direct','initial')]==[2,1]


def test_contact_tolerance():
    m = R.V.A
    check(m.U.PLAN)
    s = audit(m)
    assert s['material']
    assert s['stats']['held']['both'][0]==[15,14,3]
    assert s['stats']['held']['forecast']==[1,3,2]
    d,_ = m.load()
    assert d['legal'].shape==(49,31)
    assert np.allclose(d['mark'][:,:,1]-d['shift'][:,:,2],d['mark'][:,:1,1])
    assert np.min(d['mark'][:,:,1]-d['shift'][:,:,2])>=.84


def test_robust_practice():
    check(R.V.PLAN)
    s = audit(R)
    assert not s['passed']
    assert s['stats']['all']['vertical']==[37,5,2,1,1]
    assert s['stats']['all']['original']==[38,8,3,2,2]


def test_native_phase():
    check(P.B.PLAN)
    check(P.E.PLAN)
    s = audit(P)
    assert s['phase'] and s['sensitive']
    assert s['sensitivity']['1.0']['above']==[0,0,118]
    assert 29<s['rates']['480']['spread'][1]<31
    assert 1<s['rates']['3840']['spread'][1]<2
    with np.load(P.B.DATA) as f:
        state = f['s'][0]
        x = f['x'][0,0]
        inputs = P.B.variants(state,x)
        np.testing.assert_array_equal(inputs[0],state)
        np.testing.assert_array_equal(inputs[1,6:],0.)
        np.testing.assert_array_equal(inputs[2,:6],x)
        np.testing.assert_array_equal(inputs[3,6:],state[6:])
        np.testing.assert_array_equal(inputs[4,3:],state[3:])
        np.testing.assert_array_equal(inputs[5,3:6],x[3:])
        np.testing.assert_allclose(inputs[6::2]+inputs[7::2]-2*state,0.,atol=1.e-12)


def test_flat_depth():
    check(O.Z.ROOT/'online/protocol.json')
    s = audit(O)
    assert not s['passed'] and s['summary']['commands']==3526
    assert s['summary']['answered']==s['summary']['stats']['total']==21
    assert s['flat_totals']==dict(verified=384,qualified=8,deep=1,large=0,fallback=5)
    assert s['bounce']['repeated']==[0,5] and s['bounce']['multi']==[7,16]
    assert s['bounce']['deep']==[1,9] and s['bounce']['repeats']==[0,0]


def test_postbounce_authority():
    check(A.U.PLAN)
    s = audit(A)
    assert not s['passed']
    assert s['groups']['all']['lost']==65
    assert s['groups']['all']['recovered']==[28,14,18]
    assert s['groups']['face']['survive']==10 and s['groups']['rim']['survive']==1
    ref = np.linspace(-.8,.8,160).reshape(32,5)
    moves = A.U.variants(ref,12)
    assert abs(moves).max()<=.8
    for k,delay in enumerate(A.U.DELAYS):
        group = moves[1+20*k:21+20*k]
        j = 12+delay
        assert np.all(group[:,:j]==ref[:j]) and np.all(group[:,j+3:]==ref[j+3:])
