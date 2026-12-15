import numpy as np
from scripts.continual import body_key as j, body_key_score as s


def test_reversal_direction_and_budget():
    limits = np.array([[.125]*5,[-2.]*5,[2.]*5])
    rate = np.array([.05,0.,0.,0.,0.])
    center = np.array([.25,0.,0.,0.,0.])
    # 10 ticks to wind up, 8 available.
    assert np.isclose(j.delay(np.ones(5),limits,center,rate,15.),2.)
    assert j.delay(-np.ones(5),limits,center,rate,15.)==0
    assert j.delay(np.ones(5),limits,center,rate,17.)==0


def test_recount():
    d = j._read(j.ROOT/'results.json')
    assert d==s.report()
    assert d['coverage']['legal']==[6,6,0,0]
    assert d['coverage']['all_nine']==[2,2,0,0]
    assert not d['gate'] and d['warning_gate']
    assert d['teacher']==dict(late=[52,57],other=[21,391])
