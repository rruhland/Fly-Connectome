import numpy as np
from scripts.continual import live_low as job,live_low_score as score


def test_before_and_after_credit():
    a = job.Session(0,0,'frozen')
    a.earned = True
    prep = job.Preparation(a,'frozen')
    x = np.array([-.1,.56,.82,-.14,2.82,-3.37])
    limits = a.learner.limits
    ref = limits[1].copy()
    assert prep.command(x,ref,limits) is None
    a.paid = True
    cmd = prep.command(None,ref,limits)
    np.testing.assert_allclose(cmd,[.8]*5+[0.])
    assert not a.low
    prep.command(np.array([-.1,.56,.95,.23,-1.5,.13]),ref,limits)
    prep.command(np.array([-.01,.14,.99,.43,-4.,-.7]),ref,limits)
    assert a.low and a.used==1


def test_ignore_positive_outgoing_velocity():
    a = job.Session(0,0,'frozen')
    a.earned = True
    prep = job.Preparation(a,'frozen')
    limits = a.learner.limits
    ref = limits[1].copy()
    prep.command(np.array([-.1,.56,.82,.14,2.82,-3.37]),ref,limits)
    a.paid = True
    assert prep.command(None,ref,limits) is None


def test_paired_games():
    d = job._read(job.ROOT/'results.json')
    assert len(d['rows'])==16
    assert d['gain']==sum(r['after']-r['before'] for r in d['rows'])
    assert all(job.digest(k)==h for k,h in d['pins'].items())
