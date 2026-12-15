import numpy as np
from scripts.continual import rebound as job,rebound_score as score


def test_no_split_at_same_visibility():
    y = np.array([[1,0],[0,1],[1,1]],bool)
    assert score.split(y,np.array([12.,12.,3.])) is None
    assert score.split(y,np.array([12.,19.,3.]))==dict(actions=[0,1],gap=7.,at=15.5)


def test_all_options_preserve_the_approach():
    with np.load(job.DATA) as f:
        for u,k in zip(f['options'],f['delay'],strict=True):
            assert np.all(u[:,:k]==u[0,:k])
            assert np.max(abs(u))<=.8
    r = score.report()
    assert r==job._read(job.ROOT/'results.json')
    assert not r['advance'] and not r['fixed']
    assert r['groups']['both']['perfect']==r['groups']['both']['fixed']
