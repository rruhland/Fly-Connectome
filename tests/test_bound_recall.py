import numpy as np
from scripts.continual import bound_score as study


def test_conditioned_bounds():
    mean = np.array([-2.,0.,0.,0.,0.,.1])
    cov = np.eye(6)
    cov[1,0] = cov[0,1] = .5
    cov[5,0] = cov[0,5] = -.1
    lo,hi = -np.ones(6),np.ones(6)
    free = study.ctrl.adjust(mean,cov,lo,hi)
    np.testing.assert_allclose(free,[-1.,.5,0.,0.,0.,0.])
    assert study.ctrl.adjust(mean,cov,lo,hi,.1)[5]==.1
    lo[1] = .8
    assert study.ctrl.adjust(mean,cov,lo,hi)[1]==.8


def test_bound_records():
    r = study.report()
    assert r==study._read(study.ROOT/'results.json')
    assert r['pooled']['n']==85
