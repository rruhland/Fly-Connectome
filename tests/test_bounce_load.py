import numpy as np
import pytest

from scripts.bouncing.load_score import (LOADS, LoadDrive, recovery, score, changes, sustain_speed,
                                         CL694, HOME, build, run, DT)
from scripts.continual.bounce_lift_range import LiftRange, follow_through


def test_vertical_requirement_tracks_the_discrete_collision_model():
    from scripts.bouncing.plate_score import collision
    assert sustain_speed(.16,1.,0.)==0.
    assert sustain_speed(.16,.86,.07)==pytest.approx(.143,abs=.001)
    e,k,h = .75,.11,.16
    speed = sustain_speed(h,e,k)
    n = np.array([0.,0.,1.])
    v = -np.sqrt(-9.81/k*np.expm1(-2*k*h))*n
    out,_ = collision(v,np.zeros(3),n,speed*n,e,.1)
    assert np.log1p(out[2]**2*k/9.81)/(2*k)==pytest.approx(h)


def test_lift_excludes_static_sag_and_one_frame_spikes():
    span = LiftRange()
    initial = HOME+np.deg2rad(.75)
    np.testing.assert_array_equal(span.observe(initial),np.zeros(3))
    high = initial-np.deg2rad([10.,2.,.1,7.,10.])
    assert not span.observe(high).any()
    assert not span.observe(initial).any()
    assert not span.observe(high).any()
    medium = initial-np.deg2rad([0.,1.25,.2,6.,0.])
    expected = [.35,0.,1.5]
    np.testing.assert_allclose(np.degrees(span.observe(medium)),expected)
    np.testing.assert_allclose(np.degrees(span.observe(initial)),expected)


def test_downward_adjustment_never_reverses_or_initiates_a_command():
    a = np.array([-.7,-.6,.4,.2,.5])
    step = np.deg2rad([1.,2.,4.,2.,3.])
    offset = np.deg2rad([0.,0.,-.3,.7,0.])
    budget = np.deg2rad([0.,.1,.3])
    adjusted = follow_through(a,offset,step,budget)
    np.testing.assert_allclose(adjusted,[-.7,-.6,.1,0.,.5])
    np.testing.assert_array_equal(follow_through(a*0,offset,step,budget),a*0)
    np.testing.assert_array_equal(a,[-.7,-.6,.4,.2,.5])


def test_loaded_elbow_can_lower_but_stalls_against_gravity():
    drive = LoadDrive(HOME,LOADS["wrist"])
    target = HOME.copy()
    target[2] += np.deg2rad(2.)
    drive.issue(0.,target)
    for i in range(150):
        drive.advance(i*DT)
    lower = drive.q.copy()
    assert lower[2]>HOME[2]+np.deg2rad(1.5)
    drive.issue(.5,HOME)
    for i in range(150,500):
        drive.advance(i*DT)
    np.testing.assert_allclose(drive.q,lower)


def test_settling_and_assisted_rises_scored_together():
    row = dict(trigger=True,early=False,arrived=True,settled=True,end="edge",return_ms=300,
               hits=2*[dict(speed=.05,active=True,rise=60,tilt=0)])
    rows = [dict(fixed=row,ready=dict(row,settled=False))]
    assert score(rows)["ready"]["drift"]==1
    assert score(rows)["ready"]["repeat_return"]==0
    assert changes(rows,"ready")["repeat_return"]==dict(gained=1,lost=0)


def test_optical_loss_and_actual_return_controller_on_fake_bus():
    from scripts.bouncing.sandbox_demo import SANDBOX
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    body = LOADS["wrist"]
    for adapt in (False,True):
        def configure(t):
            t.pitch_weight = 0.
            if adapt:
                t.lift_range = LiftRange()
        r,t = run(model,arm,95962,body,"pan",configure=configure,drive_factory=LoadDrive,
                  after=recovery(95962,body.noise))
        assert r["controller"]=="Optical stream expired"
        assert t.session.stopped
        assert r["settled"] is adapt
        assert (r["return_ms"] is not None) is adapt
        assert (max(r["miss_deg"])<1.5) is adapt
