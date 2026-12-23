import numpy as np
import pytest
from scripts.continual import visible_settling as sensor
from scripts.continual.visible_settling_score import forecast, Learner


def test_no_future_encoder():
    reads = [(0., 1.), (.03, 2.)]
    assert sensor.aligned(reads, .055) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        sensor.aligned(reads, .075)


def test_forecast_is_issued_before_future_readings_and_masks_missing():
    samples = [dict(i=i, height=i, seen={'a': {'corrected': i*.5}}) for i in range(15)]
    def replay(records):
        return forecast(records, 'a', Learner(), True)
    full = replay(samples)
    assert full[6] == 0.
    assert full[8] != 0.
    for i in range(5, len(samples)):
        snap = replay(samples[:i])
        assert {key: full[key] for key in snap} == snap
        assert i+1 in snap
    samples[6]['seen']['a'] = None
    missing = replay(samples)
    assert all(k not in missing for k in (8, 9, 10))
    assert 11 in missing


def test_background_motion_corrects_a_moving_camera():
    cv2 = pytest.importorskip('cv2')
    from scripts.continual.desk_cameras import Frame, Rig, Stream, Sensor
    cv2.setNumThreads(1)
    stream = Stream(Rig(), Sensor(samples=1), False, 715)
    image = stream.image(0., lambda t: Frame(None, np.zeros(3), np.eye(3)))
    observer = sensor.Observer()
    assert abs(observer.measure(image, 0.)['raw']) < .01
    move = observer.measure(sensor.shake(image, -4.), 0.)
    assert move['raw'] > 3.
    assert abs(move['corrected']) < .3
