from pathlib import Path

import numpy as np

from scripts.experimental import tt1631_posture_practice as T
from scripts.experimental.tt4_transfer_trial import _read, _hash

E = T.E


def summary(module):
    s = _read(module.ROOT/'summary.json')
    assert _hash(module.PLAN)==s['protocol']
    assert all(_hash(Path(f))==h for f,h in _read(module.PLAN)['pins'].items())
    assert module.report(s['rows'])==s['result']
    assert len({r['prefix'] for r in s['rows']})==len(s['rows'])
    assert all(r['legal'][0]==r['paid'] for r in s['rows'])
    return s


def test_limit_and_reflection():
    limits = np.stack([np.full(6,.1),-np.ones(6),np.ones(6)])
    ref = np.array([.13,0.,0.,.7,.8,0.])
    offsets = _read(T.PLAN)['trims']
    a,b = [T.options(ref[:5],s,offsets) for s in (1,-1)]
    np.testing.assert_allclose(a-ref[:5],(b-ref[:5])*[-1,1,1,1,-1],atol=1.e-12)
    goal = a*3
    u = E.drive(ref,goal,limits)
    assert u.shape==(33,32,5) and np.abs(u).max()<=.8
    path = ref[:5]+np.cumsum(.1*u,axis=1)
    assert np.abs(path).max()<=1.+1.e-12
    np.testing.assert_allclose(path[:,-1],np.clip(goal,-1.,1.),atol=1.e-12)


def test_mixed_readout_and_separation():
    s = summary(E)
    rows = s['rows']
    assert s['result']['choice']=='lead2'
    assert s['result']['policy']['legal']==[18,7,19,15,18]
    assert all(r['label'] is None for r in rows[82:])
    center = _read(E.PLAN)['center']
    for t in rows:
        train = E.exclude(rows[:82],t)
        assert all(r['release']!=t['release'] and r['launch']!=t['launch'] for r in train)
        np.testing.assert_allclose(E.readout(train,t['early'],t['sign'],center),t['goals'])
        np.testing.assert_allclose(E.A.predict(train,t),t['alert'])


def test_offset_bank_and_causal_alert():
    s = summary(T)
    rows = s['rows']
    first = _read(E.ROOT/'summary.json')['rows']
    last = _read(T.T.ROOT/'summary.json')['rows']
    assert [r['prefix'] for r in rows]==[r['prefix'] for r in first+last]
    assert all(r['legal'][1]==t['legal'][5] for r,t in zip(rows,first))
    assert all(r['label'] is None for r in rows)
    # Changing the current and later held awards cannot change the current choice.
    k = 14
    changed = rows[:122+k]+[dict(t,legal=[not v for v in t['legal']]) for t in rows[122+k:]]
    assert T.report(changed)['picks'][:k+1]==s['result']['picks'][:k+1]


def test_action_specific_credit_ignores_unchosen_feedback():
    from scripts.experimental import tt1632_posture_credit as C
    rows = _read(T.ROOT/'summary.json')['rows']
    s = _read(C.ROOT/'summary.json')
    assert s['protocol']==_hash(C.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(C.PLAN)['pins'].items())
    assert C.report(rows)==s['result']
    later = s['result']['later']
    assert later['stats']['legal']==[17,17,17,15,17,17]
    # Invert every held award except the online player's selected action.
    changes = [dict(t,legal=[v if i==r['picks'][2] else not v for i,v in enumerate(t['legal'])])
               for t,r in zip(rows[122:],later['records'],strict=True)]
    rerun = C.panel(rows[:122],changes,_read(T.PLAN)['trims'])
    for a,b in zip(later['records'],rerun['records'],strict=True):
        assert a['picks'][2]==b['picks'][2] and a['legal'][2]==b['legal'][2]


def test_minimum_postures_for_held_faults():
    rows = _read(T.ROOT/'summary.json')['rows'][122:]
    rescue = [set(np.flatnonzero(t['legal'])) for t in rows if not t['paid'] and any(t['legal'])]
    assert len(rescue)==7
    # Six disjoint successful action sets give the lower bound. Six suffice.
    from itertools import combinations
    assert any(sum(map(len,g))==len(set.union(*g)) for g in combinations(rescue,6))
    assert all(s.intersection({1,2,4,5,6,25}) for s in rescue)
