import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scripts.continual import (
    bus_credit, camera_replay, face_check, metric_face, reachable_recall, release_stops, tool_identity,
)


def test_replacement_and_absent_measurements():
    merge = tool_identity.combine
    pooled, prob = merge(6., 5.8)
    assert 5.8 < pooled < 6. and prob > .8
    pooled, prob = merge(6., -3.)
    assert pooled == -3. and prob < 1e-12
    assert merge(None, 3.) == (3., 0.)
    for measurement in (None, 8., -8.):
        assert merge(4., measurement) == (0., 0.)


def test_credit_waits_for_a_new_encoder_reading():
    q = np.zeros(5)
    for role, frac in [('literal', 1.), ('spread', .5), ('midpoint', 1.)]:
        actor = bus_credit.Replay(role, 6.)
        first = actor.step(None, q)
        n = actor.teacher.n
        assert first[4] < 0.
        assert not actor.step(None, q+1.).any()
        assert actor.teacher.n == n
        actor.step(None, q)
        assert actor.driver.player.model.n == actor.teacher.n > n
        np.testing.assert_allclose(actor.teacher.recent[0][3], frac*first)
        np.testing.assert_allclose(actor.teacher.recent[1][3], (1.-frac)*first)


def test_low_offer_revision_respects_observation_time():
    u = np.zeros((46, 5))
    stride = np.full(5, .08)
    f = [.1, .92, .44, 0., -3., -.4]
    x = [0., -1.38, 1., 0., -3., -.2]
    assert release_stops.update(x) == 24
    assert not release_stops.options(u, stride, f, None).any()
    probes = release_stops.options(u, stride, f, x)
    assert not probes[:, :18].any()
    original, turn, drive, both, half, old, early = probes
    assert not original.any() and not turn[:, 1:3].any()
    assert not drive[:, [0, 3, 4]].any()
    np.testing.assert_allclose(turn.sum(axis=0)*stride, [-.085, 0., 0., .055, .045])
    np.testing.assert_array_equal(both, turn+drive)
    np.testing.assert_array_equal(half, both*.5)
    assert early[21, 1] > 0 == both[21, 1] == old[22, 1]


def test_projection_forgets_impossible_commands_at_the_stop():
    limits = np.array([[1.]*5, [-1.]*5, [1.]*5])
    start = np.full(5, .8)
    u = np.repeat([[.6, .6, -.6]], 5, axis=0).T
    projected = reachable_recall.project(u[None], start, limits)[0]
    np.testing.assert_allclose(projected[:, 0], [.2, 0., -.6])
    np.testing.assert_allclose(reachable_recall.feedback(projected, start, limits), projected)


def rig():
    return [dict(eye=[x, 0., 0.], rotation=np.eye(3), focal=500.) for x in (-.1, .1)]


def pixels(views, scale=1.):
    points = scale*metric_face.POINTS+[0., 0., .7]
    return np.column_stack([camera_replay.lens(v).project(points)[:, :2] for v in views])


def test_known_spacing_detects_an_incorrect_scale():
    a, b = rig()
    data = dict(outside=a, wrist=b, pixels=pixels([a, b]))
    assert metric_face.measure(data)['from_up_deg'] < 1.e-6
    data['pixels'] = pixels([a, b], .97)
    assert face_check.measure(data)['issue'] is None
    assert metric_face.measure(data)['issue'] == 'metric'


def test_stationary_check_cannot_establish_gravity():
    views = rig()
    uv = pixels(views)
    rot = Rotation.from_euler('x', 2., degrees=True).as_matrix()
    for v in views:
        v.update(eye=rot@v['eye'], rotation=v['rotation']@rot.T)
    result = metric_face.measure(dict(outside=views[0], wrist=views[1], pixels=uv))
    assert result['issue'] is None
    assert result['from_up_deg'] == pytest.approx(2.)


def test_bad_markings_never_report_an_inclination():
    views = rig()
    a, b = map(camera_replay.lens, views)
    uv = pixels(views)
    with pytest.raises(ValueError):
        metric_face.fit(a, b, uv[:7])
    with pytest.raises(ValueError):
        metric_face.fit(a, b, uv*np.nan)
    swapped = uv.copy()
    swapped[[0, 1], :2] = swapped[[1, 0], :2]
    duplicated = uv.copy()
    duplicated[1] = uv[0]
    for bad in (swapped, duplicated, uv+640.):
        result = metric_face.fit(a, b, bad)
        assert result['issue'] and 'normal' not in result and 'from_up_deg' not in result
