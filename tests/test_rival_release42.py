import json
import numpy as np
from scripts.continual import rival_release42 as player, rival_release42_score as grade


def test_acquired_response_bounded_and_removed():
    arm = player.learned.arm
    movement = json.loads(player.MOVEMENT.read_bytes())["direction"]
    x = player.learned.Reversal(arm.Memory(), movement, "constant")
    assert x.f is None
    f = [.1,0.,.25,0.,0.,0.]
    x.cue(f)
    q = np.zeros(5)
    ref = q.copy()
    ref[2] = -.45
    actions = np.array([x.step([0., -.3, 0., 0., -1.],q,ref,q) for _ in range(46)])
    assert x.weight == 1. and x.memory.n == 0
    assert .6 < actions.max() < .8
    assert not actions[:arm.tick(f)].any()
    np.testing.assert_allclose(actions.sum(axis=0),np.zeros(5), atol=1.e-12)
    x.stop()
    assert x.step(None,q,ref,ref) is ref


def test_no_change_on_missing_observation():
    x = player.learned.Reversal(player.learned.arm.Memory(), [0.,0.,.66,0.,0.], "constant")
    q = np.zeros(5)
    x.cue([0.,0.,.25,0.,0.,0.])
    for _ in range(46):
        assert x.step(None,q,q-.5,q) is q
    x.begin()
    assert x.f is None


def test_retention_uses_same_motor_control():
    path = player.stock.ROOT / "audit-earlier.json"
    d = json.loads(path.read_bytes())
    tests = grade.checks(d["data"],d["data"],d["clearance"],[])
    assert all(tests.values())
    assert not grade.checks(dict(d["data"],median=1),d["data"],d["clearance"],[])["median"]
    assert not grade.checks(d["data"],d["data"],d["clearance"],[1])["clean"]
