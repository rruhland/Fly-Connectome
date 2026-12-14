from types import SimpleNamespace

import numpy as np

from scripts.continual.compact_view import compact_axes, frame_metrics, project_ball, summarize_window


def test_compact_axes_and_projection():
    forward = np.array([-.055, -.130, -1.])
    axes = compact_axes(forward, [.43, .90, 0.])
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(-axes[:, 2], forward / np.linalg.norm(forward))
    assert np.isclose(np.linalg.det(axes), 1.)

    xy, area, full = project_ball((0, 0, .2), .02, 384, 288, 61.)
    np.testing.assert_array_equal(xy, [192, 144])
    assert full and np.isclose(area, np.pi * 61**2 * .02**2 / (.2**2 - .02**2))
    xy, _, full = project_ball((-.60, 0, .2), .02, 384, 288, 61.)
    assert 0 < xy[0] < 10 and not full
    assert project_ball((0, 0, -.2), .02, 384, 288, 61.) == (None, None, False)


def test_count_occluder_sighting_and_paired_gaps():
    geom_ids = np.ones((8, 10), dtype=int)
    geom_ids[4:6, 2:4] = 2
    mask = geom_ids == 2
    geom_name = {1: 'jaw'}.__getitem__
    sight = SimpleNamespace(area=14, clipped=False, center=[3., 5.])
    visible = frame_metrics(mask, geom_ids, sight, (np.array([3., 5.]), 8., True), geom_name)
    assert visible['detected'] and visible['visible_center']
    assert visible['ball_pixels'] == 4 and visible['silhouette_fraction'] == .5

    other = SimpleNamespace(area=18, clipped=False, center=[8., 7.])
    hidden = frame_metrics(mask, geom_ids, other, (np.array([8., 7.]), 8., True), geom_name)
    assert hidden['in_frame'] and hidden['center_occluder'] == 'jaw'
    assert hidden['other_detection'] and not hidden['detected']

    summary = summarize_window([dict(extended=visible, compact=hidden),
                                dict(extended=visible, compact=hidden),
                                dict(extended=hidden, compact=visible)])
    assert summary['compact_losses'] == 2 and summary['compact_gains'] == 1
    assert summary['compact']['longest_detection_gap'] == 2
    assert summary['compact']['center_occluders'] == {'jaw': 2}
