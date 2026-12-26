import gzip
import json

import numpy as np

from scripts.continual import arrival_posture as geometry
from scripts.continual import arrival_posture_score as score


def test_ball_bounds_match_tangent_circle_and_reject_inside_camera():
    cam = geometry.view.Rig().table()
    points = np.array([[0., 0., .02], [.1, .1, .2], [-.2, .1, .1]])
    expected = [np.minimum(uv, [639, 479]-uv).min() for uv in map(cam.sphere, points)]
    np.testing.assert_allclose(geometry.ball_margin(cam, points), expected)
    assert (geometry.ball_margin(cam, np.array([cam.eye, cam.eye+.01*cam.axes[2]])) < 0).all()


def test_cad_grid_and_eligibility_preserve_absolute_limits():
    doc = json.loads(gzip.decompress(geometry.POSES.read_bytes()))
    limits = np.asarray(doc['limits'])
    q = np.stack(list(geometry.grid(limits)))
    np.testing.assert_allclose(q[:, 1:4].sum(1), 0., atol=1.e-12)
    assert np.all(q >= limits[:, 0]+34*geometry.TICK)
    assert np.all(q <= limits[:, 1]-34*geometry.TICK)
    assert len(q) == len(doc['rows'])
    for i, series in enumerate(doc['selection']):
        mask = score.mask(doc['rows'], i)
        for j, entry in enumerate(series):
            idx = entry['index']
            assert mask[idx, j]
            assert entry['count'] == mask[:, j].sum()
            assert not doc['rows'][idx]['original']
            assert doc['routes'][str(idx)]['valid']


def test_box_bounds_selected_phase_optima():
    doc = json.loads((geometry.ROOT/'results.json').read_bytes())
    assert len(doc['rows']) == 4
    for trial in doc['rows']:
        for r in trial['results']:
            assert r['window']['best'] <= r['point']['best']+1.e-7
            assert r['point']['best'] <= r['upper']+1.e-7
