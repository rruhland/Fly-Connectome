from pathlib import Path

import numpy as np

from scripts.experimental import tt1103_native_preparation as N, tt1100_trace_audit as A
from scripts.experimental.tt4_transfer_trial import _hash, _read
from scripts.experimental.tt19_view_full_game import digest_json

P = N.P
E,T,C = P.E,P.T,P.T.C


def verify(plan):
    assert all(_hash(Path(k))==v for k,v in _read(plan)['pins'].items())


def summary(module):
    verify(module.PLAN)
    s = _read(module.ROOT/'summary.json')
    assert s['protocol']==_hash(module.PLAN)
    return s


def test_body_reconstruction_and_observer():
    verify(E.PLAN)
    verify(A.PLAN)
    first = _read(A.SUMMARY)
    assert first['protocol']==_hash(A.PLAN) and first['data']==_hash(A.OUT)
    assert first['reliable']==[10,14,16,20,37] and first['truncated']==[2,47]
    s = summary(C)
    assert s['data']==_hash(E.OUT)
    with np.load(E.OUT) as d:
        assert all(E.target(x) for x in d['cue'])
        assert d['index'].tolist()==s['eligible']==s['reliable']
        assert d['error'].max()==s['error']<1e-11
        assert np.array_equal(d['updated'][:,0],d['paid'])
        assert d['index'][d['updated'][:,1]&~d['paid']].tolist()==s['extra']==[10,14]
    q,prev,ref,q0,prev0,ref0 = np.random.default_rng(1102).normal(size=(6,6))
    delta = P.Body.body(q0,prev0,ref0)-P.Body.body(q,prev,ref)
    z = P.undo(delta,q,prev,ref)
    for actual,raw,expected in zip(z,(q,prev,ref),(q0,prev0,ref0),strict=True):
        np.testing.assert_allclose(actual[:5],expected[:5],atol=1e-12)
        assert actual[5]==raw[5]


def test_same_prefix_distinct_late_correction():
    before,after = summary(T),summary(P)
    assert not before['advance'] and after['advance']
    assert _hash(T.OUT)==before['data'] and _hash(P.OUT)==after['data']
    assert _hash(T.POLICY)==before['policy'] and _hash(P.POLICY)==after['policy']
    policy = _read(P.POLICY)
    assert policy['program']==_read(T.POLICY)['program']
    assert policy['mode']==0 and policy['kind']==0
    with np.load(T.OUT) as base,np.load(P.OUT) as obs:
        k,h = after['candidate'],after['finalist']
        assert obs['ids'][h]==k
        np.testing.assert_array_equal(obs['programs'][k],policy['program'])
        np.testing.assert_array_equal(base['programs'][0,1],policy['program'])
        assert base['fixed'][0,1].sum()==before['fixed']==5
        assert base['legal'][0,1].sum()==before['wins']==3
        legal,paid = obs['legal'][k],obs['paid']
        trials = obs['validation'][h]
        np.testing.assert_array_equal(trials[0],legal)
        assert legal.sum()==after['wins']==5
        assert obs['index'][legal&~paid].tolist()==after['saved']==[10,14,29]
        assert trials[:,paid].all()
        assert (trials[1:,legal&~paid].sum(0)>=6).sum()==after['stable']==2
        assert obs['reversed'].sum()==after['reversed']==1


def test_replayed_camera_and_native_awards():
    s = summary(N)
    plan = _read(N.PLAN)
    assert len(s['rows'])==len(plan['rows'])==12
    launches = set()
    for i,(row,case) in enumerate(zip(s['rows'],plan['rows'],strict=True)):
        assert case['launch'] not in launches
        launches.add(case['launch'])
        f = N.path(i)
        assert _hash(f)==row['file_hash']
        z = _read(f)
        assert z['protocol']==s['protocol'] and z['case']==case
        assert z['verified']['legal']==row['new']
        assert digest_json(z['tape'])==z['verified']['commands']
        pt = _read(Path(case['file']))['points'][case['j']]
        w = pt['windows'][case['k']]
        assert z['history'][:7]==w['ticks'][:7]
        assert z['tape'][:6]==pt['actions'][w['t']:w['t']+6]
        assert row['original']==pt['credit'][case['k']]['legal']
    for j,(name,_,_) in enumerate(N.ROSTERS):
        group = [r for r in s['rows'] if r['label']==name]
        assert s['gain'][j]==sum(r['new'] and not r['original'] for r in group)
        assert s['loss'][j]==sum(not r['new'] and r['original'] for r in group)
    assert s['advance']==(s['gain'][0]>=3 and sum(s['gain'][1:])>=2 and sum(s['loss'])==0)


def test_matched_body_estimates():
    from scripts.experimental import tt1103_body_effects as D
    data = _read(D.OUT)
    assert data['script']==_hash(Path(D.__file__))
    assert data['source']==_hash(N.ROOT/'summary.json')
    rows = D.assess(_read(N.ROOT/'summary.json')['rows'])
    assert data['report']==D.aggregate(rows)
    for r,record in zip(rows,data['rows'],strict=True):
        assert r['i']==record['i'] and r['label']==record['label']
        for k in ('raw','estimated'):
            np.testing.assert_allclose(r[k],record[k],atol=1e-11)


def test_secondary_launch_exclusion_and_replay():
    from scripts.experimental import tt1104_secondary_preparation as Q
    s = summary(Q)
    plan = _read(Q.PLAN)
    excluded = {pt['card']['id'] for f in _read(N.PLAN)['pins']
                if f.endswith('.json.gz') for pt in _read(Path(f))['points']}
    ids = [r['launch'] for r in s['rows']]
    assert len(set(ids))==len(ids)==4
    assert not set(ids)&excluded
    assert all(z['launch'] in (excluded if z['primary'] else ids) for z in plan['skipped'])
    for i,(row,case) in enumerate(zip(s['rows'],plan['cases'],strict=True)):
        f = Q.path(i)
        assert _hash(f)==row['file_hash']
        z = _read(f)
        assert z['protocol']==s['protocol'] and z['case']==case
        assert z['verified']['legal']==row['new']
        assert digest_json(z['tape'])==z['verified']['commands']
        pt = _read(Path(case['file']))['points'][case['j']]
        w = pt['windows'][case['k']]
        assert z['history'][:7]==w['ticks'][:7]
        assert z['tape'][:6]==pt['actions'][w['t']:w['t']+6]
        assert row['original']==pt['credit'][case['k']]['legal']
    assert s['gain']==sum(r['new'] and not r['original'] for r in s['rows'])
    assert s['loss']==sum(not r['new'] and r['original'] for r in s['rows'])
