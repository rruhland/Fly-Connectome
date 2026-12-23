import pytest

from scripts.continual.bounce_ready_latency import opportunity,wake


IDLE = dict(start=1.,sampled=1.010,ack=1.011,ref=[0.]*6,issued=[0.]*6,
            request=[0.]*5,wrote=False,late=False)
FIRST = dict(start=1.030,sampled=1.040,ack=1.049,wrote=True)


def test_only_an_already_completed_camera_event_can_advance_idle_start():
    assert wake(IDLE,1.030,1.025)==1.025
    assert wake(IDLE,1.030,1.012)==1.022
    for stamp in (1.010,1.032,float("nan")):
        assert wake(IDLE,1.030,stamp)==1.030
    for change in (dict(issued=[1.]*6),dict(request=[.01]*5),dict(wrote=True),
                   dict(retained=True),dict(late=True),dict(sampled=1.043,ack=1.044)):
        assert wake(dict(IDLE,**change),1.050,1.047)==1.050


def test_fresh_status_still_required_and_measured_write_cost_preserved():
    r = opportunity(IDLE,FIRST,1.030,(1.024,1.031,True))
    assert r["observed"]==pytest.approx(.025)
    assert r["wait"]==pytest.approx(.009)
    assert r["after_detection"]==pytest.approx(.0265)
    assert r["wake"]==pytest.approx(.0195)


def test_moving_feedback_before_a_required_mark_displaces_the_trial():
    assert opportunity(IDLE,FIRST,1.030,(1.024,1.036,True))["wake"] is None
    assert opportunity(IDLE,FIRST,1.030,(1.024,1.031,True),[1.032,1.036])["wake"] is None


def test_stalled_read_does_not_bypass_expiry():
    stall = dict(FIRST,sampled=1.073,ack=1.082)
    assert opportunity(IDLE,stall,1.030,(1.024,1.031,True))["wake"] is None
    with pytest.raises(ValueError):
        opportunity(IDLE,FIRST,1.030,(1.024,1.031,True),dispatch=-.01)


def test_slow_read_diagnostics_keep_only_completed_check_counts():
    from types import SimpleNamespace
    from scripts.bouncing.sandbox_stream import verification_counts
    entry = dict(outcome="verified_outlier",initial_c=40,confirmations_c=[32]*3)
    health = dict(phase="temperature",temperature_verification={"wrist_roll":entry})
    follower = SimpleNamespace(last_health=health)
    assert not verification_counts(follower)
    health["phase"] = "validated"
    assert verification_counts(follower)==[dict(joint="wrist_roll",outcome="verified_outlier",checks=3)]
    health["temperature_verification"]["wrist_roll"] = {}
    assert not verification_counts(follower)
