from types import SimpleNamespace
import numpy as np
from scripts.continual import background_memory as job,background_memory_score as score


def test_negative_memory_has_no_positive_output():
    def candidate(x,r):
        return SimpleNamespace(center=np.array([x,100.]),radius=r)
    m = job.observe(candidate(77.,6.))
    assert job.reject(m,None) is None
    assert job.reject(m,candidate(80.,5.)) is None
    for c in (candidate(80.,13.),candidate(80.,2.),candidate(84.,6.)):
        assert job.reject(m,c) is c
        assert job.reject(None,c) is c


def test_schedule_stratification():
    z = [0]*4
    assert score.gain([0,1,0,1],z)['passed']
    assert not score.gain([2,0,0,4],z)['passed']
    assert not score.gain([3,1,0,-1],z)['passed']
