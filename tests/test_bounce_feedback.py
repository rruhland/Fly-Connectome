import numpy as np
import pytest

from scripts.continual.bounce_feedback import Feedback


def test_learn_tracking_fraction_then_recover_one_bad_encoder():
    f = Feedback()
    q = np.zeros(5)
    f.observe(q,q)
    for i in range(40):
        command = q+np.deg2rad(.6)*(-1)**i
        q += .75*(command-q)
        np.testing.assert_array_equal(f.observe(q,command),q)
    assert f.gain[1] == pytest.approx(.75,abs=.02)
    bad = q.copy()
    bad[1] += np.deg2rad(3.)
    seen = f.observe(bad,q)
    np.testing.assert_allclose(seen,q)
    assert f.mask.tolist()==[False,True,False,False,False]
    assert f.replaced==1 and bad[1]!=seen[1]
    np.testing.assert_array_equal(f.observe(q,q),q)
    assert not f.mask.any()


def test_stalled_and_persistent_changes_are_not_hidden():
    f = Feedback()
    q = np.zeros(5)
    alt = np.full(5,np.deg2rad(3.))
    f.observe(q,q)
    for _ in range(5):
        np.testing.assert_array_equal(f.observe(q,alt),q)
    assert f.replaced==0
    np.testing.assert_allclose(f.observe(alt,q),q)
    np.testing.assert_array_equal(f.observe(alt,q),alt)
    assert not f.mask.any()
    with pytest.raises(ValueError):
        f.observe(np.full(5,np.nan),alt)


def test_real_replay_does_not_use_the_perturbed_reading_for_grouping():
    from scripts.bouncing.feedback_score import score
    from scripts.continual.bounce_servo import AXES
    raw = {key:2048 for key in AXES}
    sample = dict(action="apply_cartesian",route_checkpoints=2,payload={"live":True},
                  transitions=["moving"],targets=raw,started_monotonic=0.,elapsed_seconds=.24,
                  profile={key:dict(goal_raw=2048) for key in AXES},
                  samples=[dict(health={"time_monotonic":t},positions=raw) for t in (.06,.12,.18)])
    result = score([sample])
    assert result["close/original"]["adjusted"]==0
    assert result["close/spike"]["adjusted"]==10
    assert result["close/spike"]["mae_deg"]["last"]==0.
    sample["profile"][AXES[2]]["goal_raw"] += 1
    assert score([sample])=={}
