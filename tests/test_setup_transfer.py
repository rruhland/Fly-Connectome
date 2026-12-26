import json
from statistics import mean

import pytest

from scripts.continual import setup_transfer as run, onset_forecast as timing
from scripts.continual import restart_law as cache


def test_unseen_mount_combinations():
    seeds = set()
    for i in range(4):
        rows = list(run.offers(i))
        assert all(x[1:]==rows[0][1:] for x in rows)
        assert len(rows)==9 and rows[-1][0][1] is None
        assert all(r[0][2]==run.ANGLES[i] and r[0][0]['flex'] for r in rows)
        seeds.update(r[0][0]['seed'] for r in rows)
    assert seeds==set(range(112401,112437))
    assert sum(a<0 for a in run.ANGLES)==2


def test_observe_only_complete_onsets():
    def view(t,broken=False):
        return dict(began=t,broken=broken)
    clock = timing.Clock(8.)
    before = clock.predict()
    for partial in (None,[view(.1),view(.12,True)],[view(None),view(.12)]):
        assert clock.observe(partial) is None and clock.predict()==before
    clock.observe([view(.1),view(.12)])
    assert clock.predict()==pytest.approx(dict(equal=0,setup=8,first=20,carry=14))
    clock.observe([view(.13),view(.1)])
    assert clock.predict()['carry']==pytest.approx(-2/3)
    assert clock.predict()['first']==pytest.approx(20)


def test_logged_decisions_and_settling():
    report = json.loads((run.ROOT/'results.json').read_text())
    clock = json.loads((timing.ROOT/'results.json').read_text())
    for tag in ('center','old'):
        data = clock['reports'][tag]
        stats = report['statistics'][tag+'_carry']
        assert len(data['rows'])==4
        assert data['stages']['started']==32-stats['all']['misses']==22
        assert data['waits']=={'clearance':4}
        for history in data['rows']:
            assert history[0]['n']==0 and len(history)==9
            for i,r in enumerate(history):
                assert r['n']==sum(x['observed'] is not None for x in history[:i])
        assert all(len(r['recovery']['blade']['windows'])==13
                   for field in ('groups','waits') for r in report[field][tag+'_carry'])
    assert not clock['passed'] and not report['passed']
    assert not report['statistics']['center_carry']['first_flags']
    assert report['learned']['center']['changes']['active']['net']==5
    assert report['learned']['old']['changes']['active']['net']==-1


def test_new_session_uses_only_prior_optical_receipts():
    seeds = set()
    for i in range(8):
        for item,_,_,_ in cache.offers(i):
            seeds.add(item[0]['seed'])
        assert cache.restore(i,'cold') is None
        assert cache.restore(i,'other')==cache.restore((i+1)%8,'local')
        assert cache.restore(i,'population')==mean(cache.restore(k,'local') for k in range(8) if k!=i)
        assert cache.Memory('local').condition=='separate'
    assert seeds==set(range(112601,112625))
    assert cache.lesson([dict(effect=dict(ratio=r)) for r in (None,.63,.71)])==.63


def test_updated_return_projection_agrees_with_batch_fit():
    import numpy as np
    from scripts.continual import return_track as track
    memory = track.Calibration()
    x = np.array([[1.,.4],[1.,-2.],[1.,1.]])
    y = np.array([.7,-3.,.6])
    for j,t in enumerate(x):
        for gain in (0.,1.):
            w = np.linalg.solve(x[:j].T@x[:j]+np.eye(2),x[:j].T@y[:j]+[0.,gain])
            assert memory.predict(t[1],gain)==pytest.approx(t@w)
        memory.update(t[1],y[j])


def test_return_forecast_is_causal_and_requires_confirmed_feedback():
    from scripts.continual import return_track as track
    def marks(gaps):
        return [track.Mark(i*30,i*30,h,.2*i) for i,h in enumerate(gaps)]
    full = marks([8.,4.,2.,3.,4.,3.,2.,3.])
    trial = track.replay([('a',full[:5]),('b',full),('c',full)],-490.)
    assert trial['a']['pred']==trial['b']['pred']
    assert trial['a']['pred']['read']==120.
    assert trial['b']['n']==0 and trial['c']['n']==1
    assert trial['b']['confirmed']==210. and trial['b']['lead']==60.
    missing = full[:3]+[track.Mark(180,180,3.,.1),track.Mark(210,210,4.,.2)]
    assert not track.replay([('a',missing)],-490.)['a'].get('pred')
    with pytest.raises(ValueError):
        track.replay([('a',full),('a',full)],-490.)


def test_return_projection_reports_real_regression():
    from scripts.continual import return_track as track
    data = json.loads((track.ROOT/'results.json').read_text())
    assert all(data['scores'][i]['passed'] for i in ('1094','1096','1124'))
    desk = data['scores']['desk']
    assert not data['passed'] and desk['scored']==8 and desk['early']==6
    assert desk['later']['project']<desk['later']['activation']<desk['later']['updated']


def test_restart_relearns_with_only_one_prior_vote():
    d = json.loads((cache.ROOT/'results.json').read_text())
    assert len(d['priors'])==8
    for k in cache.ROLES:
        assert len(d['groups'][k])==16
        assert len(d['waits'][k])==8
        assert not any(r['allowed'] or r['wrote'] for r in d['waits'][k])
        for i in range(8):
            previous = cache.restore(i,k)
            prior = [] if previous is None else [previous]
            for r in d['groups'][k][2*i:2*i+2]:
                assert r['group']==i
                assert r['receipt']['ratio']==pytest.approx(mean(prior) if prior else .8)
                if r['receipt']['lesson'] is not None:
                    prior.append(r['receipt']['lesson'])
    assert len(d['contrast']['changes']['second']['by_group'])==8
    assert sum(d['first_delta'])==2 and not d['passed']
