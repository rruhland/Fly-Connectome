import numpy as np
from scripts.continual import drive_phase as job,drive_phase_score as audit


def test_reference_still_advances_at_contact():
    limits = np.tile([.1,-1.,1.],(5,1)).T
    q = np.zeros(5)
    v = np.full(5,.01)
    def step(method,t):
        return method(q,v,t,q,limits)[1]
    np.testing.assert_allclose(step(job.standard,1),step(job.standard,0))
    np.testing.assert_allclose(step(job.follow,0)-step(job.follow,1),v)
    assert abs(job.follow(q,v,1,q+.22,limits)[0]).max()<=.8


def test_stability_requires_both_signs_and_positive_net():
    lose = dict(original=True,hit=True,same=True,blocked=False,legal=False,clean=False,stable=False,motion={})
    win = dict(lose,original=False,legal=True,clean=True,stable=True)
    assert audit.compare([lose,win,win])['passed']
    assert not audit.compare([lose,win,dict(win,stable=False)])['passed']
    assert not audit.compare([lose,lose,win,win])['passed']
    assert not job.clean(dict(same=False,blocked=[],paid=True))
    assert not job.clean(dict(same=True,blocked=['a'],paid=True))


def test_controls_and_censored_trials():
    d = job._read(job.ROOT/'results.json')
    assert all(job.digest(p)==h for p,h in d['pins'].items())
    for role,rows in d['rows'].items():
        assert len(rows)==9
        score = audit.compare(rows)
        assert score==d['scores'][role] and score['original']==3
        for r in rows:
            assert r['clean']==(r['same'] and not r['blocked'] and r['legal'])
            assert not r['stable'] or r['clean']
