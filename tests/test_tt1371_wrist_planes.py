import numpy as np

from scripts.experimental import tt1374_plane_audit as report
from scripts.experimental.tt18_view import CameraFit
from scripts.experimental.tt29_vision import Sighting
from scripts.experimental.tt4_transfer_trial import _read

pilot = report.pilot
tracker = pilot.tracker


def test_synthetic_crossing_with_moving_lens():
    rebound = tracker.prior.practice()
    pre, _ = tracker.velocity_bank()
    impact = np.array([.09, -.7, rebound.height])
    rays = []
    for t in np.arange(-5, 5)/30:
        v = pre if t < 0 else pre * rebound.ratio
        point = tracker.prior.advance(impact, v, t)[:3]
        eye = np.array([-.09 + .3*t, -1.76, .76 - .12*t])
        camera = CameraFit(eye, np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]),
                           61., 384, 288)
        u, v, z = camera.project(point)
        slant = np.linalg.norm(point-eye)/z
        r = tracker.prior.BALL_RADIUS/z
        centroid = camera.center + (np.array([u, v])-camera.center)/(1-r**2)
        radius = camera.focal*r*np.sqrt(slant)
        sight = Sighting(centroid, radius, False, round(np.pi*radius**2))
        rays.append((t, *tracker.planes(camera, sight)))
    when, fit = tracker.estimate(rays)
    assert abs(when) < .0005
    # Half a 0.5 ms search interval permits ~1.1 mm of longitudinal travel.
    np.testing.assert_allclose(fit[:3], impact, atol=.0015)
    np.testing.assert_allclose(fit[3:6], pre, atol=.01)
    np.testing.assert_allclose(fit[6:], pre*rebound.ratio, atol=.01)


def test_missing_or_stale_observations_fall_back():
    reader = tracker.Readout()
    fallback = np.array([0., -.65, .8, 0., -4., 1.])
    assert reader.step(0, None, None, fallback) is fallback
    reader.turn = 0., np.r_[fallback, fallback[3:]], 0.
    assert reader.step(1, None, None, None) is not None
    assert reader.step(10, None, None, fallback) is fallback


def test_same_frames_and_live_event_counts():
    results = pilot.review.run(save=False)
    assert results == _read(pilot.review.ROOT/'summary.json')['results']
    for name, count in [('stock', 68), ('look', 99)]:
        data = results[name]['common']
        assert data['planes']['estimates'] == data[name]['estimates'] == count
        for metric in ('position_mm', 'velocity_mps'):
            assert np.all(np.array(data['planes'][metric]) < data[name][metric])
    for experiment in (pilot, report.test):
        assert report.results(experiment) == _read(experiment.ROOT/'summary.json')
