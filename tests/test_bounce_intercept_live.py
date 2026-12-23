import numpy as np
import pytest

from scripts.continual.bounce_arrival import arrival
from scripts.continual.bounce_intercept_live import Intercept, forecast, intercept_interval
from scripts.bouncing.intercept_live_audit import early_motion


def frames():
    return [[i*.048,i*.048+.020,False] for i in range(9)]


def test_idle_uses_completed_table_and_wrist_clocks():
    history = frames()
    now = history[-1][1]+.020
    assert intercept_interval(now,history)==pytest.approx(.034)
    wrist = [[stamp+.006,end+.006] for stamp,end,_ in history]
    assert intercept_interval(now,history,wrist)==pytest.approx(.040)
    wrist = [[stamp+.060,end+.060] for stamp,end,_ in history]
    # Unfinished wrist timestamps are ignored, never used to block the read.
    assert intercept_interval(now,history,[[1.,1.02]]*9)==pytest.approx(.034)
    for dt in np.arange(0.,.064,.001):
        gap = intercept_interval(history[-1][1]+dt,history,wrist)
        assert .022<=gap<=.042
    for row in history:
        row[2] = True
    assert intercept_interval(now,history,wrist)==arrival(now,history)


def test_changed_delayed_and_irregular_streams_fall_back():
    history = frames()
    now = history[-1][1]
    assert intercept_interval(now,history[:4]) is None
    for elapsed in (-.001,.070):
        assert intercept_interval(now+elapsed,history) is None
    for stamp,end,native in [(now-.050,now,False),(now+.001,now,False),
                             (now-.020,now,True),(np.nan,now,False)]:
        assert intercept_interval(now,history[:-1]+[[stamp,end,native]]) is None
    for row in history[::2]:
        row[0] += .009
    assert intercept_interval(now,history) is None


def release():
    # 22 cm drop at sensor time -.08, first moving image 40 ms later.
    def sample(t):
        z = .22-4.905*max(t+.080,0.)**2
        return dict(stamp=t,sampled=t+.040,point=[0.,0.,z])
    return [sample(t) for t in (-.240,-.190,-.140,-.090,-.040,.010)]


def test_first_approach_is_independent_of_later_frames():
    samples = release()
    rest,period,stamp = forecast(samples,np.zeros(3),0.)
    assert rest==pytest.approx(.22) and period==pytest.approx(.050)
    assert stamp==pytest.approx(np.sqrt(2*.22/9.81)-.08)
    samples[-1]["point"][2] = 5.
    assert forecast(samples,np.zeros(3),0.)==(rest,period,stamp)
    samples[-2]["point"][2] = .22
    assert forecast(samples,np.zeros(3),0.) is None
    samples[-2]["point"] = None
    assert forecast(samples,np.zeros(3),0.) is None


@pytest.mark.parametrize("kind",["fresh","unpaired","same","missing","rising","expired","inconsistent"])
def test_only_protect_previous_lift_on_confirmed_live_descent(kind):
    rule = Intercept()
    action = np.array([.03,.2,-.3,.24,.1])
    offset = np.radians([0.,-2.,-2.,-2.,0.])
    stride = np.radians(np.full(5,5.))
    vertical = np.array([-.15,-.21,.12])
    samples = release()
    def step(rows,now):
        return rule.shape(action,offset,stride,vertical,rows,np.zeros(3),0.,now,kind!="unpaired")
    assert step(samples[:-1],0.) is action
    assert rule.report()["arrival_ms"]==69
    if kind=="missing":
        samples[-1]["point"] = None
    if kind=="rising":
        samples[-1]["point"][2] = .215
    if kind=="inconsistent":
        samples[-1]["point"][2] = .06
    if kind=="same":
        samples.pop()
    out = step(samples,.103 if kind=="expired" else .050)
    if kind=="fresh":
        np.testing.assert_allclose(out,[.03,0.,-.3,.24,.1])
        assert rule.report()["protected_ms"]==[50]
        assert step(samples,.060) is action
    else:
        assert out is action and rule.report()["protected_ms"]==[]


def test_offline_low_threshold_is_not_a_release_test():
    # Merely moving the still-held ball down by 6 mm would pass this test.
    samples = [dict(stamp=i*.05,sampled=i*.05+.03) for i in range(5)]
    wrist = [[s["stamp"],s["sampled"]-.01] for s in samples]
    marks = [[None,[300,180+20*dy,20],[180,100+25*dy,25]] for dy in (0.,0.,0.,0.,.30)]
    assert early_motion(samples,marks,wrist)
    wrist[-1] = wrist[-2]
    assert not early_motion(samples,marks,wrist)
