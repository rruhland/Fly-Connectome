import sys
from pathlib import Path
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(4000,limit))
from scripts.experimental import tt1824_low_audit as G, tt1825_departure_limits as B
from scripts.experimental import tt1826_short_net_check as K
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)

F,A = G.F,G.A
S = F.S


def test_loss_accounting():
    s = _read(A.ROOT/'summary.json')
    assert all(_hash(Path(k))==h for k,h in s['pins'].items())
    assert s['stats']==A.groups(s['rows'])
    assert len({r['prefix'] for r in s['rows']})==214
    assert s['stats']['all']['won']==113
    assert s['stats']['height low']['n']==42
    assert s['stats']['height low']['won']==6
    assert sum(r.get('extrapolated',False) for r in s['rows'])==6


def test_training_vs_reselected_stroke():
    t,u = S.load(0),S.load(1)
    assert len(t[0])==18 and len(u[0])==24
    assert set(r['launch'] for r in t[0]).isdisjoint(r['launch'] for r in u[0])
    assert S.report(t[1]['legal'][:,1:33],t[1]['legal'][:,0])['selected']==18
    assert u[1]['legal'][:,19].sum()==1
    rows,fit = F.fit()
    assert fit==_read(F.PLAN)['training']
    assert fit['lost']==0 and fit['earned']==7 and fit['prior']==3
    assert {r['launch'] for r in rows}.isdisjoint(map(int,_read(F.PLAN)['deck']['fingerprints']))
    assert not F.eligible(None)


def test_live_changes():
    s = _read(G.ROOT/'summary.json')
    assert all(_hash(Path(k))==h for k,h in s['pins'].items())
    assert not s['passed'] and s['net']==0
    assert sum(v['commands'] for v in s['results'].values())==7763
    for arm in ('prior','fixed'):
        v = s['results'][arm]
        assert v['stats']['total']==v['answered']==24
        assert v['low']==[0,6] and v['bounce']['repeated']==[4,8]
        assert len(v['net'])==1
    with F.study():
        prior,fixed = [F.J.W.collect(role)[0] for role in ('prior','fixed')]
        assert G.compare(prior,fixed)==s['edits']
    old = _read(K.ROOT/'summary.json')
    assert old['script']==_hash(Path(K.__file__))
    assert old['actual']['atlas']=='TT256'
    for name in ('old','new'):
        assert any(e['kind']=='legal_return' and e['side']==-1 for e in old[name])


def test_speed_and_direction_separated():
    a = np.array([.5,-3.,1.])
    b = np.array([.2,1.,4.])
    vs = B.velocities(a,b)
    np.testing.assert_allclose(vs[0,0],b)
    np.testing.assert_allclose(np.linalg.norm(vs-a,axis=2),np.tile(np.linalg.norm(b-a)+B.GAIN,(len(B.ANGLE),1)))
    s = _read(B.ROOT/'summary.json')
    assert s['protocol']==_hash(B.PLAN)
    z = B.table([r for r in s['rows'] if r['terminal']=='own_half'])
    assert s['stats']['short']==z
    assert z['matched']==36 and z['joint']==35 and z['speed']==22 and z['pitch']==11
