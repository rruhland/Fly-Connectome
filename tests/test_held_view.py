from pathlib import Path

import numpy as np
import pytest

from scripts.continual import held_view,fall_vertical,fall_interval,clear_desk


EXAMPLES = Path('artifacts/cl1143_held_view/examples')


def test_saved_view_can_warn_in_the_presence_of_clear_marks():
    good = held_view.inspect(held_view.images(EXAMPLES/'side-0.png'))
    assert good['latest']['edges']==[True,True]
    assert not good['latest']['steady'] and good['hints']
    edge = held_view.inspect(held_view.images(EXAMPLES/'side-3.png'))
    assert edge['counts']['ball']==edge['counts']['paddle']==1
    assert edge['counts']['aligned']==0
    assert any('central' in x for x in edge['hints'])


def test_repeated_still_does_not_build_confidence():
    image, = held_view.images(EXAMPLES/'side-0.png')
    d = held_view.inspect([image]*7)
    assert d['counts']['stable']==0 and d['counts']['duplicates']==6
    assert d['latest']['issue']=='duplicate'


def test_frame_validation_and_missing_marks(tmp_path):
    with pytest.raises(ValueError):
        list(held_view.images(tmp_path))
    with pytest.raises(ValueError):
        held_view.inspect([np.zeros((640,480,3),dtype=np.uint8)])
    blank = np.zeros((480,640,3),dtype=np.uint8)
    assert held_view.inspect([blank])['counts']['ball']==0
    assert held_view.inspect([blank],True)['hints']


def ball(y):
    return (300.,100.+y*20.,20.)


def test_stationary_frames_and_feasible_onset_window():
    x = fall_interval.Window(100.,20.,500.)
    for t in [-.03,0.,.03,.06,.09]:
        x.observe(t,ball(250*max(0.,t)**2))
    assert x.margin()>0
    x.observe(.09,ball(1000.))
    assert x.n==5 and x.margin()>0
    x.observe(.10,ball(12.))
    assert x.margin()<0
    with pytest.raises(ValueError):
        x.observe(.08,ball(1.))


def fall(angle):
    rows = []
    for i in range(-7,8):
        t = .03*i
        dy = 4600*max(t,0)**2
        x = 312+max(0.,t)*41-dy*np.tan(np.radians(angle))
        rows.append(dict(gate=dict(stamp=t,read=t+.005),face=(320.,380.,70.),ball=(x,60+dy,20.)))
    return rows


def test_curvature_cancels_horizontal_velocity_and_updates_residual():
    a,b = fall(8.),fall(-4.)
    x,y = fall_vertical.Memory(),fall_vertical.Memory(once=True)
    for m in (x,y):
        assert m.observe(a)['angle']==pytest.approx(8.)
        assert m.roll==pytest.approx(8.)
        m.observe(b)
    assert x.roll==pytest.approx(6.) and y.roll==pytest.approx(8.)
    assert (x.n,y.n)==(2,1)


def test_incomplete_stream_does_not_update_roll():
    x = fall_vertical.Memory()
    a = fall(8.)
    assert x.observe(a[:10]) is None
    assert x.observe(a[:9]+a[12:]) is None
    assert x.n==0 and x.roll==0
    with pytest.raises(ValueError):
        x.observe(a[:9]+a[8:])


def test_clear_installations_are_distinct_and_offer_a_held_descent():
    keys = set()
    for g in range(4):
        rows = list(clear_desk.offers(g))
        assert len(rows)==9 and rows[-1][0][1] is None
        assert rows[1][0][1]!=rows[0][0][1]==rows[7][0][1]
        assert all(r[1:]==rows[0][1:] for r in rows)
        keys.update(r[0][0]['seed'] for r in rows)
    assert keys==set(range(114201,114237))


def test_camera_roll_rotates_sensor_plane_without_translating_camera():
    from scripts.continual import camera_bump,desk_cameras
    lens = desk_cameras.Lens(np.ones(3),np.eye(3),525,640,480)
    changed = camera_bump.rotate(lens,14.)
    np.testing.assert_allclose(changed.axes@changed.axes.T,np.eye(3),atol=1e-12)
    np.testing.assert_array_equal(changed.eye,lens.eye)
    np.testing.assert_array_equal(changed.axes[2],lens.axes[2])
    np.testing.assert_allclose(camera_bump.rotate(changed,-14.).axes,lens.axes,atol=1e-12)


def test_camera_remount_can_be_observed_without_a_permission():
    from scripts.continual.camera_bump import Calibration
    frozen,latest,none = [Calibration(k) for k in ('once','latest','none')]
    for memory in (frozen,latest,none):
        memory.observe(fall(-8.))
        memory.observe(fall(14.))
    assert frozen.roll==pytest.approx(-8.)
    assert latest.roll==pytest.approx(6.)
    assert none.roll==0.
