from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(_limit,5000))
from scripts.experimental import tt2037_public_awards as J
sys.setrecursionlimit(_limit)
A,H,B = J.A,J.H,J.B
T,K,L,G = B.T,B.K,B.T.L,B.T.G


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_static_orientation_and_slew():
    for m in (G,L):
        check(_read(m.PLAN))
    s = _read(G.ROOT/'summary.json')
    assert s['plan']==_hash(G.PLAN) and s['data']==_hash(G.DATA)
    assert s['stats']['gap']['slew']==[15,2,2,3]
    d = L.load()
    assert d['q'].shape==(87,4,8,5)
    with np.load(G.LIMITS) as f:
        stride,lo,hi = f['limits'][:,:5]
    assert (d['q']>=lo).all() and (d['q']<=hi).all()
    q = d['q'].reshape(-1,5)
    normal = G.W.V.R.Arm().pose(q)[:,3:]
    normal *= np.sign(normal[:,1:2])
    np.testing.assert_allclose(normal,d['normal'].reshape(-1,3),atol=1.e-12)
    v = L.report()
    check(v)
    assert v==_read(L.ROOT/'summary.json')
    assert v['stats']['gap']['counts']==[2,6,10,13]


def test_coaching_witnesses():
    for m in (T,A,B,H,J):
        if hasattr(m,'PLAN'):
            check(_read(m.PLAN))
        s = m.report()
        check(s)
        assert s==_read(m.ROOT/'summary.json')
    assert A.report()['verified']==17 and A.report()['unique']==12
    assert T.report()['stats']['lob']['robust']==5
    assert B.report()['stats']['learned']['later']==13
    assert J.report()['counts']['practice']==13


def test_public_motor_and_teacher_separation():
    check(_read(K.PLAN))
    s = _read(K.ROOT/'summary.json')
    assert s['plan']==_hash(K.PLAN) and s['data']==_hash(K.DATA)
    records = B.report()['rows']
    earlier = H.lessons(records[:37])
    assert len(earlier)==35 and earlier==_read(H.PLAN)['bank']
    assert all(r['i']<H.W.N for r in earlier)
    with np.load(K.DATA) as d:
        fit = {k:d[k] for k in ('keys','coef','center')}
    with np.load(G.LIMITS) as d:
        limits = d['limits']
    assert len(fit['keys'])==H.W.N
    data = list(G.records())
    for slot in range(4):
        for r in _read(J.ROOT/f'part-{slot}.json'):
            t = data[r['i']-H.W.N][2]['ticks'][0]
            public = {k:t[k] for k in ('x','ref')}
            u = H.command(public,limits,fit,r['lesson'])
            np.testing.assert_array_equal(u,r['rates'])
            assert np.isfinite(u).all() and abs(u).max()<=.8


def test_choice_and_coverage():
    from scripts.experimental import tt2038_lift_ranks as R
    s = R.report()
    check(s)
    assert s==_read(R.ROOT/'summary.json')
    assert s['wrong']+s['blocked']==20
    assert s['ranks']['1']==13 and s['ranks']['61']==31
    z = H.report()
    assert z['groups']['all']['available']==82
    assert z['groups']['repeated']['online']==7
    assert z['results']['online']['paid']==58 and not z['passed']
