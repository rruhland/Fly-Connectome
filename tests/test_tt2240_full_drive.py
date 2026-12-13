from pathlib import Path
import sys
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2242_late_window as L
from scripts.experimental.tt4_transfer_trial import _hash, _read
sys.setrecursionlimit(limit)

J,D = L.J,L.D


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_sweep_from_public_onset():
    check(_read(D.PLAN))
    s = J.report()
    check(s)
    assert s==_read(J.ROOT/'summary.json') and not s['passed']
    assert s['stats']['sweep']['paired_ids']==[13,23]
    assert s['stats']['prior']['paired_ids']==[4,24,29]
    d,_ = J.load()
    obs = D.C.load()
    with np.load(D.C.K.G.LIMITS) as f:
        limits = f['limits']
    i = 0
    for slot in range(3):
        source = D.C.R.B.C
        for r in _read(source.ROOT/str(slot)/'summary.json')['rows']:
            w = _read(Path(r['f']))['points'][r['point']]['windows'][r['leg']]
            if source.alert(w):
                t = w['ticks'][0]
                u = D.sweep(t,limits,obs['q'][i],obs['eta'][i],d['z'][i,96],D.C.A.J)
                np.testing.assert_allclose(u[0],d['u'][i,1],atol=1.e-12)
                i += 1
    assert i==D.N


def test_latest_crossing():
    check(_read(L.PLAN))
    s = L.report()
    assert s==_read(L.ROOT/'summary.json') and not s['passed']
    assert [s['stats'][k]['later'] for k in ('geometry','drive','ramp','free')]==[16,0,0,0]
    with np.load(L.DATA) as f:
        rows = f['results']
    assert rows.shape==(D.N,5,21)
    assert np.all(np.diff(np.nan_to_num(rows[:,:,0]),axis=1)<=0)
    r = rows[np.isfinite(rows[:,:,0])]
    p = L.S.body.Arm().pose(r[:,7:12])
    np.testing.assert_allclose(r[:,12:15],p[:,:3],atol=1.e-12)
    np.testing.assert_allclose(r[:,15:18],p[:,3:]*np.sign(p[:,4:5]),atol=1.e-12)
    delta = r[:,1:4]-r[:,12:15]
    np.testing.assert_allclose(np.sum(delta*r[:,15:18],axis=1),.026)
    assert r[:,18].max()<=.065
