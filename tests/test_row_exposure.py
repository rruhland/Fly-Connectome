"""Camera timing and matched score checks on CL1708."""
import gzip
import json

import numpy as np
import pytest

pytest.importorskip('cv2')

from scripts.continual.row_exposure import ARCHIVE, FILM, ROOT, RowStream, cam, schedule
from scripts.continual.row_exposure_score import check, lows, size


@pytest.mark.parametrize("scan", [0., -.032, .032])
def test_every_row_integrates_equal_energy_at_the_correct_time(scan):
    sensor = cam.Sensor()
    times, weights = zip(*schedule(sensor, scan))
    np.testing.assert_allclose(np.sum(weights, axis=0), sensor.samples, atol=1e-6)
    np.testing.assert_allclose(np.array(times) @ weights / sensor.samples,
                               scan * np.linspace(-.5, .5, 480), atol=1e-9)
    assert np.min(weights) >= 0 and np.max(weights) <= 1
    assert max(times) < sensor.age


def test_cannot_render_future_rows():
    with pytest.raises(ValueError, match="after camera"):
        list(schedule(cam.Sensor(age=.03), .032))


@pytest.mark.parametrize("wrist", [False, True])
def test_sensor_row_goes_to_correct_axis_after_left_turn(wrist):
    sensor = cam.Sensor()
    stream = RowStream(cam.Rig(), sensor, wrist, 36, .032)
    first_moment = np.zeros(stream.background.shape[:2] + (1,))
    for time, bands in stream.bins:
        for axis, w in bands:
            first_moment[axis] += time * (1 if w is None else w)
    moment = first_moment[:, :, 0] / sensor.samples
    if wrist:
        moment = np.rot90(moment, k=-1)
    expected = np.broadcast_to(np.linspace(-.016, .016, 480)[:, None], (480, 640))
    np.testing.assert_allclose(moment, expected, atol=1e-9)


def test_read_clock_size_and_local_low():
    marks = [dict(frame=t, read=t + .01, gap=g)
             for t, g in zip((-.05, .01, .04, .07, .10), (0., 3., None, 1., 4.))]
    assert lows(marks) == [(.07, .11)]
    assert [size(dict(ratio=r)) for r in (None, .65, .9, 1.45)] == [False, False, True, False]


def test_no_benefit_claim_from_one_attempt():
    outcome = check({"top": [0., 1.], "bottom": [2., 2.], "global": [1., 1.]})
    assert not outcome["global"]["passed"] and outcome["bottom"]["passed"]


def test_reproduces_global_without_seeing_the_physical_archive():
    reference = json.loads(ARCHIVE.read_bytes())
    views = json.loads(gzip.decompress(FILM.read_bytes()))["modes"]
    assert views["global"]["frames"] == reference["frames"]
    assert views["global"]["held_px"] == reference["held_px"]
    for mode in views.values():
        marks = [m for g in mode["frames"] for m in g]
        assert len(marks) == 225
        assert sum(m["wrist"] for m in marks if m["read"] >= .45) == 68
        assert max(m["ratio"] for m in marks if 0 <= m["read"] < .15) < 1.45


def test_selected_timing_sensitivity_reconstructs_from_gap_series():
    data = json.loads((ROOT / "resolution.json").read_bytes())["trials"]
    for trial in data.values():
        for count in ("11", "33"):
            for row in trial[count].values():
                marks = [dict(frame=t, read=r, gap=g) for (t, r), g in
                         zip(trial["times"], row["gaps"], strict=True)]
                assert [list(pair) for pair in lows(marks)] == row["lows"]
