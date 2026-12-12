from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,_limit))
from scripts.experimental import tt2091_deep_native as N, tt2104_depth_practice as P
sys.setrecursionlimit(_limit)
H,C,V = N.H,P.C,P.C.V


def check(s):
    assert all(_hash(Path(k))==v for k,v in s['pins'].items())


def test_geometry():
    check(_read(H.PLAN))
    s = _read(H.ROOT/'summary.json')
    check(s)
    assert s==H.report() and not s['better']
    assert s['solved']==[4537,14180,2784]
    assert s['test']['optical']==dict(legal=6,robust=2)
    assert s['prior']['optical']['legal']==9
    assert s['test']['geometry']['legal']==4


def test_verified_depth():
    s = _read(N.ROOT/'summary.json')
    check(s)
    teachers = _read(H.ROOT/'summary.json')['rows'][15:]
    with np.load(H.G.LIMITS) as f:
        limits = f['limits']
    optics = H.Z.E.bank()[2]
    for r,v in zip(teachers,s['rows'],strict=True):
        assert r['prefix']==v['prefix'] and v['exit_error']<1.e-7
        assert v['award']['kind']=='legal_return' and v['award']['side']==1
        b = _read(H.Z.ROOT/'summary.json')['rows'][r['i']]
        point = _read(Path(b['f']))['points'][b['point']]
        tick = point['windows'][b['leg']]['ticks'][0]
        q,eta = H.K.predict(tick['x'],optics)
        rates, = H.T.motion(tick['ref'],limits,q,eta,r['optical']['z'])
        np.testing.assert_allclose(rates,v['rates'],atol=1.e-12)


def test_rebound_change():
    check(_read(V.V.ROOT/'online/protocol.json'))
    s = _read(V.ROOT/'summary.json')
    check(s)
    assert s==V.report() and not s['passed']
    assert s['bounce']['changes']['rise']==[0,0]
    assert s['by_type']['target']['n']==4
    assert s['bounce']['deep']==[0,5]


def test_training_approaches():
    for i in range(4):
        check(_read(C.R.ROOT/str(i)/'prior/protocol.json'))
        check(_read(C.ROOT/str(i)/'protocol.json'))
    s = _read(C.ROOT/'summary.json')
    check(s)
    assert s==C.report() and s['passed']
    assert [v['panel'] for v in s['panels']]==C.R.PANELS


def test_drill_reconstruction():
    check(_read(P.PLAN))
    s = _read(P.ROOT/'summary.json')
    check(s)
    assert s==P.report()
    prior = H.B.Q.S.models()[0]
    panels = _read(C.ROOT/'summary.json')['panels']
    training = [r['prefix'] for p in panels[:3] for r in p['rows'] if r['alert']]
    held = [r['prefix'] for r in panels[3]['rows'] if r['alert']]
    held.extend(r['prefix'] for r in _read(N.ROOT/'summary.json')['rows'])
    assert set(training).isdisjoint(held)
    for mode in P.MODES:
        with np.load(P.ROOT/f'{mode}.npz') as d:
            assert d['prefixes'].tolist()==training+held
            it = iter(d['records'])
            motor,_ = P.learn(mode,d['x'],prior,lambda z:next(it))
            for k in motor:
                np.testing.assert_allclose(motor[k],d[k],atol=1.e-12)
            for j,m in enumerate((None,motor)):
                pred = P.predict(mode,d['q'],prior,m)
                np.testing.assert_allclose(pred,d['moves'][:,j],atol=1.e-12)


def test_local_timing_transfer():
    from scripts.experimental import tt2107_timed_transfer as M
    check(_read(M.P.PLAN))
    bank = _read(M.A.ROOT/'summary.json')
    check(bank)
    assert bank==M.A.report() and not bank['passed']
    assert bank['coverage']['combined']==dict(n=18,nominal=10,stable=0,phase=15,best=2)
    check(_read(M.PLAN))
    t = _read(M.ROOT/'summary.json')
    assert t==M.report() and not t['direct'] and not t['practice']
    assert t['stats']['rank']==[3,5,5,10,15]
    with np.load(M.P.DATA) as d,np.load(M.DATA) as saved:
        costs = d['records'][:,1,:,:-1]
        costs[31:] = np.nan
        np.testing.assert_array_equal(M.order(d['x'],costs[:31]),saved['actions'])


def test_second_rebound_option():
    from scripts.experimental import tt2111_rebound_audit as Q
    check(_read(Q.R.ROOT/'online/protocol.json'))
    s = _read(Q.ROOT/'summary.json')
    check(s)
    assert s==Q.report() and not s['passed']
    assert s['summary']['answered']==21 and s['applied']==6
    assert s['bounce']['changes']['rise']==[0,0] and max(s['forecast_errors'])<.05


def test_wrist_signal():
    from scripts.experimental import tt2120_wrist_response as R
    s = _read(R.ROOT/'summary.json')
    check(s)
    assert s==R.report()
    carried = s['runs']['carry']
    assert carried['public_reversals']==carried['contacts']==9
    assert carried['matched'][2]['award'] is None
    assert carried['matched'][2]['vz']<1.<s['runs']['reset']['matched'][2]['vz']


def test_wrist_velocity_update():
    from scripts.experimental import tt2121_wrist_impulse as U
    check(_read(U.PLAN))
    s = _read(U.ROOT/'summary.json')
    check(s)
    assert s==U.report() and not s['passed']
    assert [r['count'] for r in s['rows']]==[4,14,3,14]
    assert [r['awards'] for r in s['rows']]==[5,14,12,14]
    assert s['rows'][2]['ticks']==270 and s['rows'][2]['reason'] is None
