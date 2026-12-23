import numpy as np
import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.plate_score import BODIES
from scripts.bouncing.plumb_audit import archived
from scripts.bouncing.plumb_score import Comparison, Setup, camera_axes, settle
from scripts.continual.bounce_plumb import Plumb, descent, direction, drift, observe, transverse


def test_falling_path_excludes_hand_motion_and_later_flights():
    rows = [(.10,[310,120,22]),(.16,None),(.20,[311,130,22]),
            (.25,[315,170,22]),(.30,[320,220,22]),(.35,[250,170,22])]
    line = descent(rows,.26)
    np.testing.assert_allclose(line,[.1,298.])
    assert descent(rows+[(.8,[1,450,22])],.26)==line
    assert descent(rows,None) is None
    assert descent([(.1,[311,120,22]),(.2,[311,149,22]),(.3,[311,183,22])],.22) is None
    assert descent([rows[0],rows[0],*rows[1:]],.26) is None
    assert descent([(t,[x[0]+(25 if t==.25 else 0),*x[1:]]) for t,x in rows if x],.26) is None


def test_transverse_direction_orthogonal_to_every_camera_ray_on_line():
    line = (.13,334.)
    h = transverse(line)
    for v in (151.,301.):
        ray = np.array([line[0]*v+line[1]-320.,v-240.,600.])
        assert abs(ray@h)<1.e-10
    for yaw in (-1.5,.4,2.6):
        rot = camera_axes(yaw,.13,.08)
        np.testing.assert_allclose(rot.T@rot,np.eye(3),atol=1.e-14)
        assert np.linalg.det(rot)==pytest.approx(1.)
        assert rot[1,2]<0.


@pytest.mark.parametrize("angle",[-1.8,-.6,.5,2.7])
def test_identify_both_axis_signs_from_an_ordinary_lift(angle):
    u = np.array([np.cos(angle),np.sin(angle)])
    h,n = np.array([1.,0.,0.]),np.array([0.,0.,1.])
    p,r = -.065,.013
    x,y = u@[p,r],u@[r,-p]
    after = np.array([x,y,np.sqrt(1.-x*x-y*y)])
    np.testing.assert_allclose(direction(n,after,h,(p,r)),u)
    assert direction(n,n,h,(p,r)) is None
    assert direction(n,after,h,(0.,0.)) is None
    assert direction(n,after,n,(p,r)) is None


def sequence():
    rows,enc = [],[]
    for i in range(18):
        t = i*.04
        y = [120.]*9+[140.,180.,240.,302.,246.,203.,198.,211.,241.]
        x = 320.+max(0,i-12)*4.
        # Known axis movement under pinhole projection at the principal point.
        p = -.056 if i>=12 else 0.
        n = np.array([p,-1.,-.28])
        n /= np.linalg.norm(n)
        shape = 76**2*(np.eye(2)-np.outer(n[:2],n[:2]))
        rows.append((t,[x,y[i],20.],[320.,240.],shape))
        enc.append((t,np.array([0.,0.,0.,p,0.])))
    return rows,enc


def test_post_drop_measurement_and_archive_roundtrip():
    rows,enc = sequence()
    m = observe(rows,.4,enc)
    assert m["axis"][0]>.98 and m["views"]>1
    assert m["error"]==pytest.approx(0.,abs=1.e-10)
    assert m["drift"]==pytest.approx(.1/3.)
    assert drift(rows[:12],(0.,320.),.4) is None
    record = dict(active=.4,samples=[dict(stamp=t) for t,*_ in rows],
                  marks=[[c,x,None] for _,x,c,_ in rows],
                  exchanges=[dict(sampled=t,q=q) for t,q in enc])
    old = archived(record)
    assert old["line"] and old["projected_tilt_deg"] is None
    record["table_outlines"] = [[t,shape.tolist()] for t,_,_,shape in rows]
    result = archived(record)
    np.testing.assert_allclose(result["orientation"],m["axis"])
    assert result["drift_deg"]==pytest.approx(np.degrees(m["drift"]))


def test_motion_weighting_needs_repeated_measurements():
    rows,enc = sequence()
    assert observe(rows,.4,enc,weighted=True)["axis"][0]>.98
    assert observe(rows[:15],.4,enc)["axis"] is not None
    assert observe(rows[:15],.4,enc,weighted=True)["axis"] is None


def test_moving_camera_studies_keep_the_intended_drives():
    profiles = {"original":BODIES["bright"]}
    for study in ("turn_view","turn_grip"):
        c = Comparison(study)
        assert c.study=="turn" and c.profiles(profiles)==profiles
        c.fixture("weighted",200,0,profiles["original"],None)
        assert c.sensors["weighted"].mode=="rebound"
    for study in ("weak_warp","warp"):
        assert "original" not in Comparison(study).profiles(profiles)


def test_no_hidden_movement_or_persistence_across_camera_jump():
    state = Plumb("rebound")
    reading = dict(slope=0.,error=.01,axis=np.array([1.,0.]),launch=np.zeros(2),drift=.10)
    state.update(None,[0.,0.])
    state.update(reading,[0.,0.])
    assert not state.request().any()
    state.update(dict(reading,drift=None),[0.,0.])
    assert not state.request().any()
    state.update(reading,[0.,0.])
    np.testing.assert_allclose(state.request(),np.deg2rad([-3.,0.]))
    state.update(dict(reading,slope=.3),[0.,0.])
    assert not state.request().any()
    assert not settle(BODIES["slow"],np.zeros(2)).any()
    assert 0.<settle(BODIES["slow"],np.deg2rad([3.,0.]))[0]<np.deg2rad(3.)


def test_paired_fixture_hides_offsets_and_preserves_scene():
    initial = Setup(200,0,BODIES["slow"],True,np.zeros(2))
    moved = Setup(200,0,BODIES["slow"],True,np.deg2rad([1.,2.]))
    np.testing.assert_allclose(moved.rotation,initial.rotation)
    np.testing.assert_allclose(moved.mount,initial.mount)
    assert np.any(moved.pose(None)!=initial.pose(None))
    turn = Setup(200,0,BODIES["slow"],True,np.zeros(2),True)
    assert not np.allclose(turn.rotation,initial.rotation)
    np.testing.assert_array_equal(turn.mount,initial.mount)


def test_desk_retains_only_outline_in_same_view_as_center():
    frames = DeskFrames([320,340,76],0.)
    rows = []
    for t in (1.,2.):
        marks = dict(blade=[310.,344.],ball=None)
        if t==1.:
            marks["shape"] = np.diag([42.,11.])
        rows.append(dict(stamp=t,mode="auto",fast=False,shape=np.eye(2),registered=marks))
    list(frames.take(dict(table=rows,arm=[]),2.))
    assert list(frames.outlines)==[1.]
    np.testing.assert_array_equal(frames.outlines[1.],np.diag([42.,11.]))
