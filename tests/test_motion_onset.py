import numpy as np
import pytest
from scripts.continual import motion_onset as trial, motion_onset_score as measure

UNIT = trial.timed.UNIT


@pytest.mark.parametrize('delay',range(4))
def test_onset_is_first_directed_travel(delay):
    f = trial.Onset()
    q = np.zeros((5,5))
    q[:delay+1,2] = 16
    q[1:delay+1,0] = -6
    q[delay+1:,0] = 4
    q *= UNIT
    ref = np.array([10,0,0,0,0])*UNIT
    f.begin(q[0],np.zeros(5))
    for i in range(4):
        f.observe(ref,q[i+1])
        assert f.count==int(i>=delay)
    assert f.shift==delay==measure.first_change(ref,q)
    f.clear()
    assert f.observe(np.zeros(5),q[0])==delay and f.count==1


def test_threshold_rounding_and_no_weak_or_late_lesson():
    f = trial.Onset()
    z = np.zeros(5)
    step = UNIT*np.array([0.,1.,0.,0.,0.])
    for size,motion in ((3,5),(12,4),(5,2.49)):
        f.begin(z,z)
        for _ in range(4):
            f.observe(size*step,motion*step)
        f.observe(size*step,size*step)
        assert f.count==0
    f.begin(z,z)
    f.observe(5*step,z)
    assert f.observe(5*step,2.51*step)==1 and f.count==1
    f.begin(z,z)
    f.clear()
    assert f.observe(step*5,step*4)==1 and f.count==1


@pytest.mark.parametrize('rule',('local','retain'))
def test_only_retained_onset_visible_at_new_cue(rule,monkeypatch):
    p = trial.Player.__new__(trial.Player)
    p.fit = trial.Onset()
    p.fit.shift = p.lag = 3
    p.latest = np.ones(5)
    p.age,p.rule = 1,rule
    monkeypatch.setattr(trial.timed.Player,'cue',lambda *args: None)
    p.cue({'q':np.zeros(5)},1)
    assert p.delay()==(1 if rule=='local' else 4)
    assert p.fit.remaining==4
