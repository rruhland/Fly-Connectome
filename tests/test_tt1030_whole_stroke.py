from pathlib import Path

import numpy as np

from scripts.experimental import tt1030_strike_planes as P, tt1031_phase_programs as T
from scripts.experimental.tt4_transfer_trial import _hash, _read


def verified(m):
    s = _read(m.ROOT/'summary.json')
    assert s['protocol']==_hash(m.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(m.PLAN)['pins'].items())
    return s


def test_strike_planes():
    s = verified(P)
    y,paid = np.array(s['legal']),np.array(s['paid'])
    assert y.shape==(53,97) and np.array_equal(s['params'],P.proposals())
    assert sum(y[:,0]==paid)==s['agreement']==52
    assert int(y[~paid,1:].any(1).sum())==s['capacity']==9
    assert list(map(P.family,s['keys']))==s['groups']
    assert P.pick(s['groups'],y[:,1:],paid)==s['best']
    assert not s['advance']


def test_program_is_causal():
    d = np.random.default_rng(1031).normal(size=(32,5))
    z = np.random.default_rng(1032).normal(size=(5,T.D))
    z[:,0] = [-.1,0.,.1,.2,.35]
    for t in (5.,11.2,21.5):
        full = T.movement(d,t,z)
        for j in range(1,len(d)+1):
            np.testing.assert_allclose(T.movement(d[:j],t,z),full[:,:j],atol=1e-12)
        np.testing.assert_array_equal(T.movement(d,t,np.zeros(T.D))[0],d)


def test_shared_programs():
    s = verified(T)
    assert _hash(T.POLICY)==s['policy']
    policy = _read(T.POLICY)['policy']
    original = verified(P)
    all_ids = []
    for k,h in enumerate(s['files']):
        assert _hash(T.path(k))==h
        r = _read(T.path(k))
        assert r['protocol']==s['protocol'] and r['choice']==policy[k]
        all_ids.extend(r['ids'])
        assert all(T.group(original['keys'][i])==k for i in r['ids'])
        paid = np.array(r['paid'],bool)
        assert paid.tolist()==[original['paid'][i] for i in r['ids']]
        if not r['choice']:
            continue
        first,final = r['history'][0],r['history'][-1]
        assert np.array_equal(np.array(first['legal'])[:,0],np.array(original['legal'])[r['ids'],0])
        g,l,u = T.terms(np.array(final['legal']),paid)
        a,b,c = T.terms(np.array(r['challenge']),paid)
        j = r['result']['index']
        h = final['order'][j]
        assert u[h]>=2 and c[j].mean()>0
        assert r['result']==dict(index=j,saved=g[h],lost=l[h],noise_saved=a[j].mean(),noise_lost=b[j].mean())
        assert final['z'][h]==r['choice']
    assert sorted(all_ids)==list(range(53))
    assert s['advance']==(s['saved']-s['lost']>=10 and s['lost']<=3 and s['robust']>=6)


def test_blended_readout():
    from scripts.experimental import tt1032_blended_stroke as W
    s = verified(W)
    assert s['policy']==_hash(W.POLICY)
    policy = _read(W.POLICY)['policy']
    launches = W.players()
    updated = np.repeat(np.asarray(verified(P)['paid'])[:,None],5,axis=1)
    for k,r in enumerate(s['results']):
        j = r['selected']
        if j is None:
            assert policy[k] is None
            continue
        assert r['candidates'][j]==policy[k]
        ids,paid = np.array(r['ids']),np.array(r['paid'])
        y = np.array(r['legal'])
        worst = np.stack([T.terms(y[mask],paid[mask])[2].mean(1)
                          for label in np.unique(launches[ids]) if (mask:=launches[ids]!=label).any()]).min(0)
        np.testing.assert_allclose(r['minimum'],worst)
        g,l,_ = T.terms(y,paid)
        assert worst[j]>0 and g[j,0]>=2 and l[j,0]==0
        updated[ids] = y[:,j]
    g,l,_ = T.terms(updated,np.array(verified(P)['paid']))
    assert g.tolist()==s['saved']==[8]*5 and l.tolist()==s['lost']==[0,0,0,1,0]


def test_held_trajectory_audit():
    from scripts.experimental import tt1033_stroke_transfer as V
    s = verified(V)
    y = np.array(s['legal'])
    paid = np.array([c['paid'] for c in s['cases']])
    valid = paid==y[:,0]
    active = np.array([c['changed'] for c in s['cases']])
    assert y.shape==(77,3) and np.flatnonzero(~valid).tolist()==s['discrepancies']==[13]
    assert y[:,0].tolist()==_read(V.H.SUMMARY)['teacher_original']
    assert int((active&valid).sum())==41 and int((active&valid&paid).sum())==33
    assert (y[~active]==y[~active,0:1]).all()
    assert y[valid].sum(0).tolist()==s['stats']['wins']==[55,51,51]
    g,l,_ = T.terms(y[valid],paid[valid])
    assert g.tolist()==s['stats']['saved']==[0,2,1]
    assert l.tolist()==s['stats']['lost']==[0,6,5] and not s['advance']


def test_transfer_breakdown():
    from scripts.experimental import tt1034_transfer_limits as L
    s = _read(L.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    recreated = L.audit(_read(L.V.W.ROOT/'summary.json'),_read(L.V.ROOT/'summary.json'))
    assert all(s[k]==v for k,v in recreated.items())
    assert s['training']==[[4,8],[0,13]] and s['transfer']==[[6,2],[6,27]]
    assert len(s['leave_one_game_out'])==24 and max(s['leave_one_game_out'])==-3
