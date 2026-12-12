from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt1265_oblique as player
from scripts.experimental import tt1267_oblique_review as audit
from scripts.experimental import tt1268_oblique_prefix as prefix
from scripts.experimental.tt29_vision import Lens, Sighting


def camera():
    return Lens(384, 288, 134).at(np.zeros(3), np.diag([1., -1., -1.]))


def test_oblique_silhouette_vs_frame_edge():
    cam = camera()
    def elongated(x, y, n=100):
        return Sighting(np.array([x, y]), np.sqrt(n/np.pi), True, n)
    full = elongated(320., 30.)
    assert player.silhouette(cam, full) is full
    assert player.silhouette(cam, elongated(380., 30.)) is None
    assert player.silhouette(cam, elongated(320., 1.)) is None
    assert player.silhouette(cam, elongated(320., 30., 3)) is None
    assert player.silhouette(cam, None) is None


def test_bridge_requires_a_recent_prediction_and_consistent_left_image():
    cam = camera()
    loc = np.array([0., 0., 1.])
    v = np.array([0., -2., 1.])
    turn = 12., loc, v, -v
    near = Sighting(cam.center + [.5, 0], 2., False, 13)
    far = Sighting(cam.center + [10., 0], 2., False, 13)
    point = player.bridge(cam, near, turn, 12.)
    np.testing.assert_allclose(cam.project(point)[:2], player.eye.center(cam, near))
    assert 0 < np.linalg.norm(point - loc) < .025
    for sight, prediction, time in ((near, turn, 12.16), (near, turn, 11.94),
                                    (far, turn, 12.), (near, None, 12.), (None, turn, 12.)):
        assert player.bridge(cam, sight, prediction, time) is None


def test_new_readout_scoped_to_paired_table_only():
    m = player.CameraPlayer.__new__(player.CameraPlayer)
    m.left = camera()
    m.nominal = object()
    m.calibration = player.eye.Registration()
    m.table = SimpleNamespace(checkpoint=lambda: None, begin_point=lambda: None)
    m.bounce = SimpleNamespace(reset=lambda: None)
    m.begin('table')
    assert isinstance(m.tracker.vision.eye.filter, player.ObliqueReadout)
    m.begin('bounce')
    assert m.previous is None and m.tick == 0
    m.left = None
    m.begin('table')
    assert isinstance(m.tracker, player.shared.observations.WristOnly)


def test_taped_incoming_pairs_live_scores_and_geared_drops():
    data = audit.review()
    assert data == audit.read(audit.ROOT/'summary.json')
    before, ellipse, after = (data['replay'][k] for k in (audit.BASE, audit.ELLIPSE, audit.NEW))
    assert all(r['estimates'] == r['ticks'] == 135 for r in (before, ellipse, after))
    for metric in ('position_mm', 'velocity_mps'):
        assert np.all(np.array(after[metric]) < ellipse[metric])
        assert np.all(np.array(ellipse[metric]) < before[metric])
    assert data['records'][audit.BASE]['total'] == 23
    assert data['records'][audit.NEW]['total'] == 25
    assert [data['drops'][k]['score'] for k in ('wrist', 'hybrid')] == [21, 22]


def test_prefix_uses_each_original_motor_and_opening():
    data = prefix.review()
    assert data == audit.read(prefix.ROOT/'summary.json')
    assert data['control'] == [0, 3, 3, 2, 3, 0, 3, 3]
    assert len(data['revised']) == len(data['receipts']) == 8
