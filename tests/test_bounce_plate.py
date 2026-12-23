import numpy as np
import pytest

from scripts.bouncing.plate_score import (Drive, BODIES, DT, RADIUS, HOME, CL694, build,
                                          compare, collision, run, trace_error)
from scripts.continual.bounce_balance import Level


def test_impact_in_surface_frame_and_coulomb_limit():
    n = np.array([0.,0.,1.])
    surface = .25*n
    v = np.array([2.,0.,-1.])
    out,spin = collision(v,np.zeros(3),n,surface,.8,.1)
    assert (out-surface)@n == pytest.approx(.8*1.25)
    assert out[0] == pytest.approx(2.-.1*1.8*1.25)
    assert spin[1]>0
    out,spin = collision(v,np.zeros(3),n,surface,.8,1.)
    assert (out+np.cross(spin,-RADIUS*n))[0] == pytest.approx(0.)
    np.testing.assert_allclose(collision(out,spin,n,surface,.8,.5),(out,spin))


def test_lag_load_and_stall():
    drive = Drive(HOME,BODIES["slow"])
    drive.issue(0,HOME+.2)
    for i in range(27):
        drive.advance(i*DT)
    np.testing.assert_array_equal(drive.q,HOME)
    drive.advance(27*DT)
    assert drive.velocity[3] == pytest.approx(drive.a*DT)
    for i in range(28,110):
        drive.advance(i*DT)
    assert np.rad2deg(drive.velocity[3]) == pytest.approx(11)
    np.testing.assert_array_equal(drive.q[1:3],HOME[1:3])


def test_log_replay_is_relative_and_never_uses_future_commands():
    rows = [dict(sampled=i/30,q=HOME+.01,ref=HOME,issued=HOME,wrote=True) for i in range(5)]
    rows[-1]["issued"] = HOME+.2
    record = dict(active=1/30,exchanges=rows)
    report = trace_error(record)
    assert report["samples"]==4
    assert report["duration_ms"]==100
    assert all(max(err)==0 for err in report["mae_deg"].values())
    rows[1]["issued"] = HOME+.2
    second = trace_error(record)
    assert max(second["mae_deg"]["bright"])>0
    assert max(second["mae_deg"]["slow"])<max(second["mae_deg"]["bright"])


def test_count_displaced_returns():
    def row(mm):
        return dict(hits=[dict(rise=v) for v in mm])
    assert compare([dict(a=row([150,170]),b=row([])),dict(a=row([30]),b=row([170]))],
                   "a","b")==dict(gained=1,lost=1,net=1,without_best=-1)


def test_level_keeps_translation_and_rotates_derivatives():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    from scripts.continual.bounce_mount import Mounted
    arm = Mounted(Arm(),46.)
    level = Level(arm,HOME)
    np.testing.assert_allclose(level.pose(HOME)[0,3:],[0.,0.,1.],atol=1.e-6)
    q = HOME+.01
    np.testing.assert_allclose(level.pose(q)[:,:3],arm.pose(q)[:,:3])
    u = np.eye(5)*.0001
    diff = (level.pose(q+u)-level.pose(q-u)).T/.0002
    np.testing.assert_allclose(level.tangent(q),diff,atol=1.e-8)


def test_paired_replay_and_memory():
    from scripts.bouncing.sandbox_demo import SANDBOX
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    case = model,arm,93500,BODIES["bright"]
    passive,_ = run(*case,"hold")
    assert passive["first_ms"] is None and passive["hits"]
    assert not any(e["active"] or e["speed"] for e in passive["hits"])
    a,trial = run(*case,"level")
    b,_ = run(*case,"carry")
    assert a==b and a["trigger"] and not a["early"] and a["first_ms"]>0
    assert a["hits"][0]["active"]
    learned = trial.drop.learner.export()
    c,_ = run(model,arm,93532,BODIES["slow"],"carry",memory=learned)
    assert c["updates"]>learned.updates
    assert c["hits"][0]["speed"]==0
