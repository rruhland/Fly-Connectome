"""Mechanical reachability checks. No policy or simulator at import."""
import numpy as np
import pytest

from scripts.continual import impact_window99 as study, impact_window99_score as score


def test_wait_and_stop():
    u=np.zeros((60,5))
    assert score.validate(u,60,0,4)==0
    assert not np.any(score.delayed(u,0))
    u[4,1]=4
    u[5:,1]=12
    assert score.validate(u,4,6,4)==8
    v=score.delayed(u,6)
    assert v[4,1]==0 and np.all(v[5:,1]==4)
    assert score.validate(v,4,6,4)==4


def test_rejects_late_and_rapid_changes():
    u=np.zeros((60,5))
    u[4:,3]=6
    assert score.validate(u,4,7,8)==0
    with pytest.raises(ValueError):
        score.validate(u,4,7,4)
    with pytest.raises(ValueError):
        score.validate(u,5,7,8)
    u[7:,1]+=1
    with pytest.raises(ValueError):
        score.validate(u,4,7,8)


def test_reference_limits_and_timing():
    # Generate arbitrary rate histories against a released public simulation.
    p,k,_,cfg=study.previous.source("shared",0)
    w=study.origin(p[0],k,cfg,4)
    v=np.random.default_rng(32099).integers(-21,22,(64,36,3))
    before=w.mem.copy()
    for limit in (4,8):
        answer,y=study.evaluate(w,v,limit,True)
        assert np.all(w.mem==before)
        assert np.max(abs(y))<=34
        for row,a in zip(y,answer,strict=True):
            u=np.zeros((60,5))
            u[4:40,1:4]=row
            u[40:]=u[39]
            score.validate(u,4,40,limit)
            assert a[3]>=a[1]>=a[2]
        first=np.zeros((60,5))
        first[4:40,1:4]=y[0]
        first[40:]=first[39]
        score.check(score.verify(p[0],k,cfg,first,4,40,limit),answer[0])


def test_invalid_batches():
    for v in (np.zeros((2,0,3)),np.full((2,4,3),np.nan),np.ones((1,61,3))):
        with pytest.raises(ValueError):
            study.evaluate(None,v,4)
