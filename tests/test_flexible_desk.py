import numpy as np
import pytest
from scripts.continual import flexible_desk as desk


def locked_player():
    player = desk.Vision()
    for i in range(5):
        view = dict(face=[300, 320, 80], ball=[300, 100, 20], stamp=i*.033)
        assert player.observe(view, [200, 120, 20]) is None
    assert player.lock is not None
    return player


def test_missing_mark_and_gap_break_velocity_history():
    p = locked_player()
    def sight(t, y):
        return p.observe(dict(face=None, ball=[300, y, 20] if y else None, stamp=t), [200, 160, 20])
    assert sight(.17, 101) is None
    assert sight(.20, None) is None
    assert sight(.23, 122) is None
    assert sight(.34, 167) is None
    packet = sight(.37, 198)
    assert packet['released']
    assert packet['vz'] == pytest.approx(-.031/.03)
    assert set(packet) == {'y', 'z', 'vy', 'vz', 'released'}


def test_exposure_cannot_see_a_future_frame():
    world = desk.World(desk.optics.Rig(), 71400, 'still')
    with pytest.raises(ValueError, match='Unavailable exposure'):
        world.sample(0.)
    world.advance(-1, [[1., True, 0., 0., .008, 0., 0., 1.]])
    assert world.sample(-.001).base[2] == 0.
    assert world.sample(0.).base[2] == .008


def test_residual_motion_can_change_impact_with_identical_encoder_pose():
    def impact(gain):
        world = desk.World(desk.optics.Rig(blade_gain=gain), 71400, 'drop')
        world.ball = np.array([0., 0., .027])
        world.velocity = np.array([0., 0., -1.])
        frame = world.frames[0]
        raised = desk.replace(frame, flex=.0006)
        world.move(.003, False, frame, raised, .003)
        return world.hits[0]
    rigid, flex = impact(0.), impact(.65)
    assert rigid['speed'] == 0.
    assert flex['speed'] == pytest.approx(.13)
    assert flex['outgoing'][2] > rigid['outgoing'][2]
