import numpy as np
import pytest

from scripts.continual.bounce_measured import GuardedGap, Measured
from scripts.continual.bounce_damping import Damping
from scripts.continual.bounce_rise_drive import RiseDrive, Unload
from scripts.bouncing.joint_report import trace


def series(monkeypatch,*,support,detached=True,recorded=None):
    # Approximate the measured radii and displacement from a 20 Hz lock.
    # Attachment labels are controlled here independently of image quality.
    signals = iter(support)
    monkeypatch.setattr("scripts.continual.bounce_measured.fingers",lambda *args:next(signals))
    monkeypatch.setattr("scripts.continual.bounce_measured.patch",lambda *args:None)
    times = []
    options = {} if recorded is None else dict(gaps=recorded,replay=[],observations=[],edges=[],checks=[])
    g = GuardedGap([384,358,57],timing=times,enabled=False,**options)
    for i in range(9):
        times.append([i*.048,i*.048+.004])
        g.observe(i*.048,[389,256,14],[311,56,27],[384,358])
    times.append([.432,.435])
    g.observe(.432,[389,261,14],[311,61,27],[384,358])
    assert not g.released
    times.append([.480,.483])
    value = g.observe(.496,None,[313,102 if detached else 66,27],[384,358])
    assert value is None  # The table sighting remains missing.
    g.verify()
    return g


def test_gap_release_needs_two_distinct_observations_and_two_separations(monkeypatch):
    g = series(monkeypatch,support=["separate","separate"])
    assert g.released and g.cue=="gap" and len(g.gaps)==2
    assert series(monkeypatch,support=[],recorded=g.gaps).released
    assert not series(monkeypatch,support=["attached"]).released
    assert not series(monkeypatch,support=["separate","attached"]).released
    ambiguous = series(monkeypatch,support=["separate",None])
    assert not ambiguous.released and ambiguous.rest is not None
    assert not series(monkeypatch,support=["separate"],detached=False).released
    with pytest.raises(ValueError,match="Invalid gap observation"):
        series(monkeypatch,support=[],recorded=g.gaps[:1])


def test_measured_never_advances_to_an_unseen_contact():
    relay = Measured()
    for t,h in ((0.,.155),(.050,.075)):
        relay.capture(t,[0.,0.,h])
        relay.table = t
    np.testing.assert_allclose(relay.read(.108,True),[0,0,.075])
    relay.table = None
    assert relay.read(.108,True) is None
    relay.pending = .098,np.array([0.,0.,.039]),(.039,.04,.075)
    np.testing.assert_allclose(relay.read(.108,True),[0.,0.,.039])
    assert relay.read(.17,True) is None
    assert relay.bridged==[]


def test_joint_report_preserves_subcount_held_request():
    goal = [0.]*6
    sample = dict(start=.995,sampled=1.,sensed=1.0004,chosen=1.001,before_write=1.0011,ack=1.006,
                  ref=goal,q=[.01]*6,issued=goal,request=[.005]*5,wrote=False,retained=True)
    data = dict(exchanges=[sample],active=1.,drive=dict(joints=list('abcdef')))
    rows = trace(data,[.1]*5)
    r = rows[0]
    assert r["operation"]=="retain" and r["request_step_deg"]>0.
    assert r["write_ms"] is None and r["ack_ms"]==6.
    assert r["motion_deg"]==r["goal_change_deg"]==0.
    assert r["convert_ms"]==.1
    assert r["error_before_write_deg"]<0.


def test_damping_stalled_arm_does_not_stack_lift_or_leak_through_hold():
    vertical = np.array([-.36,-.30,-.175])
    d = Damping()
    origin = np.zeros(3)
    step = np.radians([-1.,-1.,-3.])
    np.testing.assert_array_equal(d.apply(step,origin,origin,vertical),step)
    offset = step.copy()
    for _ in range(25):
        delta = d.apply(np.full(3,-.025),offset,origin,vertical)
        assert np.all(delta<=0.)
        offset += delta
    assert offset@vertical<=.02401
    assert np.all(d.apply(origin,offset,origin,vertical)==0.)
    assert np.all(d.apply(-step,offset,origin,vertical)>0.)
    # Fresh encoders unlock more lift, up to the total face pitch band.
    for _ in range(20):
        delta = d.apply(step,offset,offset,vertical)
        offset += delta
    assert .024<offset@vertical<=.038
    assert -offset.sum()<=np.radians(6.501)


def test_damping_never_introduces_a_step_or_switches_sign():
    d = Damping()
    rng = np.random.default_rng(281)
    for _ in range(300):
        requested,offset,measured = rng.uniform(-.04,.04,(3,3))
        requested[rng.integers(0,3)] = 0.
        got = d.apply(requested,offset,measured,np.array([-.35,-.21,-.12]))
        assert np.all(got*requested>=0.) and np.all(abs(got)<=abs(requested))


def test_rise_feedback_needs_closing_gap_and_reuses_only_a_measured_lift():
    drive = RiseDrive(.16)
    action = np.array([.2,-.4,0.,.2,-.3])
    for i,v in enumerate([160,180,164,162]):
        drive.observe(i*.05,([100,200],[100,v,12],None),12,50)
        np.testing.assert_array_equal(drive.apply(i*.05,action),action)
    drive.observe(.2,([100,200],[100,173,12],None),12,50)
    assert len(drive.events)==1
    assert drive.events[0][1]==30.
    changed = drive.apply(.23,action)
    assert -.60-1.e-8<=changed[1]<-.4
    np.testing.assert_array_equal(changed[[0,2,3,4]],action[[0,2,3,4]])
    np.testing.assert_array_equal(drive.apply(.30,action),action)
    drive.observe(.25,(None,[100,182,12],None),12,50)
    np.testing.assert_array_equal(drive.apply(.25,action),action)


def test_rising_paddle_and_missing_blade_cannot_teach_short_bounce():
    drive = RiseDrive(.16)
    for i,(face,ball) in enumerate([(200,161),(200,180),(180,160),(200,180),
                                    (None,161),(200,158),(200,180)]):
        drive.observe(i*.05,([100,face] if face else None,[100,ball,12],None),12,50)
    assert not drive.events


def test_unload_only_after_two_near_frames_and_a_measured_lift():
    feedback = Unload()
    offset = np.radians([.4,-.3,-4.,-1.5,-2.])
    vertical = np.array([-.32,-.30,-.13])
    def apply(t,travel=1.):
        return feedback.apply(t,0.,offset,travel*offset[1:4],vertical)
    def mark(t,y,by=300):
        feedback.observe(t,([100,by],[100,y,13],None),13,58)
    mark(.25,282)
    assert apply(.27) is None
    assert apply(.28) is None
    feedback.observe(.30,(None,None,None),13,58)
    mark(.35,280)
    assert apply(.36) is None
    mark(.40,271,290)
    assert apply(.41,0.) is None
    change = apply(.42)
    assert feedback.changes==[.42]
    assert np.all(abs(change)<=np.radians(.68))
    assert np.all(abs(change+offset)<abs(offset))
    assert np.all(change*offset<0)
    # A clear new flight releases the correction on the same readout.
    mark(.45,240,290)
    assert apply(.46) is None


def test_unload_ignores_a_free_fall_and_a_sighting_off_the_blade():
    feedback = Unload()
    offset = np.radians([0.,-1.,-4.,-1.,0.])
    for i,(x,y) in enumerate(((100,214),(100,254),(100,281),(100,259),(170,281),(170,283))):
        now = .2+i*.05
        feedback.observe(now,([100,300],[x,y,13],None),13,58)
        assert feedback.apply(now,0.,offset,offset[1:4],np.array([-.32,-.3,-.1])) is None
    assert not feedback.changes
