from pathlib import Path
import sys
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2313_drill_reuse as U
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)

Q,S,J = U.Q,U.S,U.Q.J
H,X,T = S.H,S.X,S.T
R = H.R


def pins(doc):
    assert all(_hash(Path(k))==v for k,v in doc['pins'].items())


def test_geometry_on_low_shots():
    pins(_read(R.PLAN))
    s = R.report()
    assert s==_read(R.ROOT/'summary.json')
    assert s['results']['challenge']['face']==[2,2]
    assert s['results']['later']['rim']==[4,19]
    assert s['covered']==62 and s['rescued']==16
    with np.load(R.DATA) as f:
        a,m,won = f['approach'],f['motion'],f['legal'].astype(bool)
    g = H.B.features(a,m)
    dz = m[:,:,2]-a[:,:,6]
    assert np.isclose(np.median(dz[g['face']&won]),-.013,atol=.001)
    assert np.isclose(np.median(dz[g['rim']&~won]),-.071,atol=.001)


def test_joint_fit():
    s = H.report()
    assert s==_read(H.ROOT/'summary.json')
    assert s['context'] and s['protect'] and not s['passed']
    assert [g['aligned']['paid'] for g in s['groups'].values()]==[54,28,2]
    g = s['groups']['later']
    assert [g[k]['robust'] for k in ('prior','aligned')]==[19,17]
    assert g['aligned']['saved']==8 and g['aligned']['lost']==5
    with np.load(R.DATA) as f,np.load(H.P.ROOT/'carry.npz') as d:
        inputs = dict(f)
        height = d['height']
    fit = T.train(inputs,height,'aligned')
    for k in ('pose','x','eta','initial_legal'):
        inputs[k][T.N:] = 0
    height[T.N:] = -10.
    altered = T.train(inputs,height,'aligned')
    for k in fit:
        np.testing.assert_array_equal(fit[k],altered[k])


def test_rapid_coverage():
    X.verify()
    s = J.report()
    pins(s)
    assert s==_read(J.ROOT/'summary.json')
    assert s['original']==[2,2] and s['drops']==9 and s['union']==[14,6]
    assert not any(s[k] for k in ('potential','reuse','passed'))
    carry = s['roles']['carry']
    assert carry['curve']=={'1':2,'6':3,'24':6,'48':7,'96':9}
    assert carry['choices']['local']['won']==[0,2]
    d = J.check('carry')
    assert d['legal'][11,12] and d['legal'][:14,12].sum()==1 and d['legal'][14:,12].sum()==6
    y = np.hstack([J.check(role)['legal'] for role in S.ROLES])
    stable = np.hstack([J.check(role)['shifts'].all(2) for role in S.ROLES])
    rows = [r for root in X.PANELS.values() for r in _read(root/'summary.json')['panels']['online']['rows']
            if r['optical_height']<=S.P.LIMIT]
    for cases,expected in [([r['drop']>=1 for r in rows],(9,8,4)),
                           ([r['v']['depth']>=1.1 for r in rows],(9,6,2))]:
        assert (sum(cases),y[14:][cases].any(1).sum(),stable[14:][cases].any(1).sum())==expected


def test_order_uses_cross_outcomes():
    pins(_read(Q.PLAN))
    s = Q.report()
    assert s==_read(Q.ROOT/'summary.json')
    assert s['prefer_coverage'] and not any(s['passed'].values())
    assert s['outcomes']['coverage']['curve']==[5,9,10,11,15]
    y,_,order = Q.load()
    for j in range(3):
        y[np.arange(14),j*15+1+np.arange(14)] ^= True
    for mode in order:
        assert Q.rank(y[:14],mode)==order[mode]


def test_on_deep_drill():
    pins(_read(U.PLAN))
    s = U.report()
    pins(s)
    assert s==_read(U.ROOT/'summary.json')
    assert s['errors'] and not s['passed'] and not s['selection']
    assert s['results']['coverage']==dict(curve=[5,9,14,17,21],paired=1,available=6)
    assert s['results']['wins']['curve'][-1]==16


def test_failure_information():
    from scripts.experimental import tt2314_failure_information as F
    pins(_read(F.PLAN))
    s = F.report()
    pins(s)
    assert s==_read(F.ROOT/'summary.json')
    assert s['grades'] and not s['touch']
    for group,counts in [('rapid',[15,11,10,12]),('drill',[21,15,16,15])]:
        assert [s['groups'][group][mode]['curve'][-1] for mode in F.MODES]==counts


def test_separate_error_sources():
    from scripts.experimental import tt2315_error_source as E
    pins(_read(E.PLAN))
    s = E.report()
    pins(s)
    assert s==_read(E.ROOT/'summary.json')
    for name,group in s['groups'].items():
        assert group['original']==_read(E.F.ROOT/'summary.json')['groups'][name]['graded']['curve']
        assert group['binary']==_read(E.F.ROOT/'summary.json')['groups'][name]['touch']['curve']
