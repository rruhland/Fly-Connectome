
import numpy as np
import pytest

from scripts.continual import renew_motion as play, renew_motion_score as grade


def test_repeat_is_counted_but_not_written_twice_in_simulation():
    tape = [(0.,[.5,.5,.5],[0.,0.,0.]),(34.,[.7,.7,.7],[.2,.1,.3])]
    m = play.SimulationProfile()
    assert len(m.follow(tape))==1
    old = m.save()
    assert m.follow(tape)==[] and m.save()==old
    with pytest.raises(ValueError,match='Repeated activation'):
        play.arm.Profile(old).follow(tape)


def test_first_modified_action_needs_renewal_with_shared_inputs():
    r = dict(x=0,warm=[],idle=[],prefix=[],local_body=[],cue={},estimate=0)
    before = dict(obs=dict(now=0.),encoder=[0],issued=[0])
    after = dict(before,issued=[1],renewed={'seen':2})
    assert grade.first_change(dict(r,trace=[before,after]),dict(r,trace=[before,before]))==1
    with pytest.raises(AssertionError):
        grade.first_change(dict(r,trace=[dict(after,encoder=[.5])]),dict(r,trace=[before]))
    with pytest.raises(AssertionError):
        grade.first_change(dict(r,trace=[dict(before,issued=[2])]),dict(r,trace=[before]))


def test_reuse_does_not_advance_archived_clock():
    model = grade.pitch.Motor()
    model.period = 6.5
    u,v = np.array([30.,-16.,14.]),np.array([1.,0.,-2.])
    du = grade.follow(model,(3.7,8.),[.5,.5,.5],u,v,.71,2.2)
    assert model.period==6.5
    assert np.max(abs(du-v))<=4 and np.max(abs(du))<=8 and np.max(abs(u+du))<=34
