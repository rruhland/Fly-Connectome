from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash, _read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(4000,_limit))
from scripts.experimental import tt1781_depth_cue as Q, tt1782_route_depth as R
from scripts.experimental import tt1783_depth_transfer as T, tt1784_whole_stroke as H
from scripts.experimental import tt1785_depth_native as V
sys.setrecursionlimit(_limit)


def check(module):
    p = _read(module.PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    s = _read(module.ROOT/'summary.json')
    assert s['protocol']==_hash(module.PLAN)
    return s


def test_packet_and_optical_calibration():
    assert Q.cue(None) is None
    packet = [0.,-.55,.81,0.,-3.,-1.]
    d = Q.Depth()
    prior = d.estimate(packet)
    target = Q.optical_target([dict(x=packet),dict(x=[0.,-.70,.81,0.,-3.,1.])])
    np.testing.assert_allclose(target,.64)
    d.update(packet,None)
    assert d.estimate(packet)==prior
    d.update(packet,target)
    assert abs(d.estimate(packet)-target)<abs(prior-target)
    assert d.estimate([0.,-.7,.79,0.,-3.,1.]) is None


def test_trigger_and_release():
    s = check(Q)
    assert not s['passed']
    for j,expected in [('0',7),('6',5)]:
        v = s['reports'][j]
        rows = [r for r in v['rows'] if r['panel']>1543]
        assert len(rows)==106
        for k,t in v['later'].items():
            assert Q.grade(rows,k)==t
            assert t['deep']==7 and t['caught']==expected and t['false']==0
    r = check(R)
    assert all(t['estimate']>=Q.DEEP for t in r['rows'])
    assert r['stats']==R.S.stats(np.array([t['legal'] for t in r['rows']]))
    assert r['stats']['cover']==1


def test_held_programs():
    c = check(R.C)
    assert len(c['rows'])==24 and not c['errors']
    assert _hash(R.C.DATA)==c['fixture']
    s = check(T)
    assert len(s['rows'])==4 and not np.any([r['matched'] for r in s['rows']])
    assert [r['launch'] for r in s['rows'] if r['wins']]==[8051]
    assert all(_hash(Path(k))==h for k,h in _read(H.PLAN)['pins'].items())
    v = _read(V.ROOT/'summary.json')
    assert all(_hash(Path(k))==h for k,h in v['pins'].items())
    found = set()
    for i,r in enumerate(s['rows']):
        t = _read(H.ROOT/f'run-{i}.json')
        assert t['protocol']==_hash(H.PLAN) and t['prefix']==r['prefix']
        assert t['launch'] not in t['sources']
        for k in ('cold','warm'):
            a = t[k]
            wins = np.flatnonzero(a['legal'])
            assert np.shape(a['legal'])==(H.ROUNDS,H.N)
            assert a['first']==(wins[0]+1 if len(wins) else None)
            if a['paid']:
                found.add((t['launch'],k))
    assert found=={(8051,'warm'),(8051,'cold'),(10720,'warm')}
    assert found=={(a['launch'],a['role']) for a in v['rows']}
    assert all(a['exit_error']<1.e-7 and a['award']['side']==1 and
               np.max(np.abs(a['rates']))<=.8 for a in v['rows'])
