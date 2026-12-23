from dataclasses import replace
import math
import numpy as np
import pytest
from scripts.continual.desk_cameras import Rig, Frame, Sensor, Stream, Flex, oscillator
from scripts.continual.desk_camera_score import ring


def still():
    return Frame(np.array([0., 0., .225]), np.zeros(3), np.eye(3))


def test_wrist_follows_arm_and_fixed_camera_observes_it():
    rig = Rig()
    a = still()
    dz = np.array([0., 0., .01])
    b = replace(a, base=a.base+dz, ball=a.ball+dz)
    np.testing.assert_allclose(rig.wrist(a).project(a.ball), rig.wrist(b).project(b.ball))
    assert rig.table().project(b.ball)[1] < rig.table().project(a.ball)[1]
    assert rig.table().project(a.ball+[0., .01, 0.])[0] > rig.table().project(a.ball)[0]
    c = replace(b, flex=.005)
    assert not np.allclose(rig.wrist(c).project(b.ball), rig.wrist(b).project(b.ball))
    assert rig.face(c)[2] > b.base[2]


def test_clock_rejects_future_exposure():
    assert Sensor().exposure(1.).max() < 1.
    with pytest.raises(ValueError):
        Sensor(shutter=.04, age=.001).exposure(1.)


def test_persistence_and_oscillation_after_stopping():
    f = Flex(*oscillator())
    for _ in range(80):
        f.advance(.001, .25)
    residual = [f.advance(.001, 0.) for _ in range(1500)]
    assert min(residual) < -.001 and max(residual) > .001
    assert abs(residual[-1]) < .00002
    assert math.isclose(ring()['dip_px'], -11.3)
    assert math.isclose(ring()['recovery_px'], 11.8)


def test_sensor_rotation_and_detector():
    pytest.importorskip('cv2')
    for wrist in (True, False):
        stream = Stream(Rig(), Sensor(samples=1), wrist, seed=711)
        frame = still()
        image = stream.image(.03, lambda _: frame)
        assert image.shape == ((640, 480, 3) if wrist else (480, 640, 3))
        row = stream.read(.03, lambda _: frame)
        assert 15 < row['ball'][2] < 32
        assert (row['face'] is None) == wrist
        with pytest.raises(ValueError):
            stream.read(.03, lambda _: frame)
        assert stream.read(.25, lambda _: replace(frame, ball=None))['ball'] is None


def test_missing_features_never_fabricate_a_mark():
    from scripts.continual.sensor_residual import History, SensorError
    h = History()
    model = SensorError(np.zeros((5, 5)), np.ones((5, 2)))
    assert model.predict('local', h.observe(.1, None, None), None, False) == (None, 0.)
    x = h.observe(.2, 4., 1.)
    assert x[0] == 0.
    assert model.predict('local', x, 1., False)[1] == 0.
    with pytest.raises(ValueError):
        h.observe(.19, 3., .8)
