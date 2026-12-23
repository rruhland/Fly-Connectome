import numpy as np
import pytest

from scripts.continual.bounce_pitch import project, response, strength
from scripts.bouncing.pitch_score import paired, Grip, TRANSFER
from scripts.bouncing.plate_score import HOME, CL694, build, run


def test_first_acknowledged_stroke_not_idle_or_static_droop():
    q = np.deg2rad([3.,4.,-1.,-2.,0.,0.])
    ref = q+.12
    rows = [dict(sampled=i/30,ref=ref.tolist(),q=q.tolist(),wrote=False,
                 issued=(ref+.1).tolist()) for i in range(7)]
    rows[2]["wrote"] = True
    rows[2]["issued"] = (ref-np.deg2rad([0,1,1,1,0,0])).tolist()
    rows[5]["q"] = (q-np.deg2rad([99,.25,.5,.3,99,99])).tolist()
    assert response(rows,None) is None
    assert response(rows[:5],1/30) is None
    assert response(rows,1/30)==pytest.approx(1.05)
    assert strength(response(rows,1/30))==pytest.approx(.5)
    assert strength(-.45)==0 and strength(3.)==1
    assert strength(None) is None
    rows[5]["q"][1] += 1.
    assert response(rows,1/30) is None
    rows[5]["sampled"] += .02
    assert response(rows,1/30) is None


def test_pitch_uses_radians_and_preserves_differential_drive():
    offset = np.deg2rad([2.,-1.,.5,-2.,1.])
    stride = np.deg2rad([1.,2.,3.,4.,1.])
    action = np.array([.2,-.4,-.3,-.2,-.1])
    before = offset+stride*action
    after = offset+stride*project(action,offset,stride,1.)
    np.testing.assert_array_equal(before[[0,4]],after[[0,4]])
    np.testing.assert_allclose(np.diff(before[1:4]),np.diff(after[1:4]))
    assert -3.<np.rad2deg(sum(after[1:4]))<0
    np.testing.assert_array_equal(project(action,offset,stride,0.),action)
    for invalid in (-1.,np.nan,1.1):
        with pytest.raises(ValueError):
            project(action,offset,stride,invalid)


def test_paired_counts_exclude_passive_rebounds():
    hit = dict(active=True,speed=.03,rise=130)
    win = dict(hits=[hit,hit])
    loss = dict(hits=[hit,dict(hit,speed=-.03),dict(hit,active=False)])
    cases = [dict(adapt=win,desk=loss),dict(adapt=loss,desk=win)]
    assert paired(cases,"desk")["repeated"]==dict(gained=1,lost=1)


def test_projected_joint_budget_and_waiting_hold():
    from scripts.bouncing.sandbox_demo import SANDBOX
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    def enable(t):
        t.pitch_weight = 1.
    _,trial = run(model,arm,95700,TRANSFER["fast_skew"],"pan",
                  configure=enable,world_factory=Grip)
    assert trial.active is not None
    for row in trial.session.log:
        request = np.array(row["request"])
        step = trial.stride*request
        target = np.array(row["ref"][:5])+step
        assert max(abs(request))<=.8
        assert np.rad2deg(max(abs(step)))<=1.75+1.e-8
        assert np.rad2deg(max(abs(target-trial.home)))<=8.+1.e-8
        assert np.all(target>=trial.limits[:,0]-1.e-8)
        assert np.all(target<=trial.limits[:,1]+1.e-8)
        assert row["ref"][5]==row["issued"][5]
        if row["sampled"]<trial.active:
            assert not request.any()
