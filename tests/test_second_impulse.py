import numpy as np
from scripts.continual import second_impulse as player,second_impulse_score as score


def flight(start,velocity):
    return [dict(t=start-.033,vz=-.3,y=-.01)]+[
        dict(t=start+dt,vz=.5,y=.01+velocity*dt) for dt in (0,.033,.066,.099)]


def test_cross_two_flights():
    marks = flight(.5,.14)+flight(.8,-.09)
    np.testing.assert_allclose(player.change(iter(marks)),-.23)
    assert player.change(marks[:7]) is None
    assert player.change(marks[:5]+marks[6:]) is None
    assert player.change([None]) is None


def test_continual_trim_against_independent_fit():
    learner = player.Calibration()
    history = []
    for velocity in (-.13,.8,-.13,-.13,-.13,.29):
        marks = flight(.5,.08)+flight(.8,velocity)
        learner.learn(iter(marks))
        trace = [dict(started=True,stopped=False,obs=dict(samples=marks))]
        history.append(dict(trace=trace))
        np.testing.assert_allclose(learner.read(),score.estimate(history),rtol=0,atol=1.e-12)
        assert abs(learner.read())<=2.5
    old = learner.read()
    learner.learn([])
    assert learner.read()==old


def test_hold_is_not_a_lesson():
    marks = flight(.4,.11)+flight(.75,-.18)
    trace = [dict(started=True,stopped=True,obs=dict(samples=marks))]
    assert score.velocity_change(trace) is None
    assert score.estimate([dict(trace=trace)])==0
