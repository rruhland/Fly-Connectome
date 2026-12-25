import numpy as np
from scripts.continual import single_donor as run
from scripts.continual import single_donor_score as score


def test_evidence_does_not_survive_next_assignment():
    limits = np.tile(np.array([[.08],[-1.],[1.]]),(1,5))
    for frozen in (True,False):
        m = run.Response(limits,frozen)
        m.begin()
        broad = m.priors.copy()
        strong = np.zeros_like(broad[0])
        strong[-1] = 1.
        m.receive(strong)
        assert np.all(m.priors[0,-1]>.9)
        m.start(np.zeros(5))
        for i in range(3):
            m.act(np.zeros(5),np.zeros(5),np.full(5,.25))
        assert bool(np.all(m.likelihood==1.))==frozen
        m.begin()
        m.receive(None)
        np.testing.assert_array_equal(m.priors,broad)
        assert np.all(m.likelihood==1.)


def test_prior_replay_from_observed_encoders():
    limits = run.source.engine.motor.Motor(False).limits[:,:5]
    pairs = score.rebuild(limits)
    assert len(pairs)==4
    for a,b in pairs:
        assert not np.allclose(a,b)
        for p in (a,b):
            np.testing.assert_allclose(p.sum(axis=0),1.)
    k='same'
    d = run.worker._read(run.ROOT/k/'live-0.json.gz')
    prior = .9*pairs[0][0]+.1*run.live.base.prior()[:,None]
    assert score.check_game(d['games'][0],d['traces'][0],prior,limits,False)==(d['games'][0]['returns']>0)


def test_awards_exclude_the_feed_and_retain_streaks():
    d = run.worker._read(run.ROOT/'results.json')
    for k in run.ROLES:
        m = d['summaries'][k]
        assert sum(m['first_legal'])==12-m['zeros']
        assert m['play']['replies']+m['play']['misses']==m['total']
    for name,check in d['contrasts'].items():
        a,b = (d['summaries'][k] for k in name.split('_'))
        assert check['motion']==(a['play']['speed_jerk_ratio'][1]<=1.1*b['play']['speed_jerk_ratio'][1])
        assert check['passed']==(check['score_pass'] and check['motion'])
    assert d['contrasts']['same_opposite']['first_change']==[0]*12
    assert d['contrasts']['same_locked']['first_change']==[1]*12
