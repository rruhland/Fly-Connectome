import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import ready_transient as estimator

ROOT = Path('artifacts/cl1606_ready_transient')


def test_transient_uses_timing_without_using_pose_or_static_gain():
    u = np.tile(np.r_[0., 2., 4., 5., [6.]*8][:, None], (1, 3))
    q = np.vstack([u[0], u[:-1]])
    w = np.zeros((2, 3, 8))
    w[0, :, 0] = 1.
    w[1, :, 1] = 1.
    loss = estimator.penalty(u, q, w)
    assert loss[0] > 0 == loss[1]
    np.testing.assert_allclose(estimator.penalty(u-10, q+.5*u+5, w), loss)
    np.testing.assert_array_equal(estimator.penalty(u*0, q, w), [0., 0.])


def test_matched_poses_and_stationary_ties():
    data = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))
    assert len(data['prefixes']) == 48 and len(data['rows']) == 384
    still = set()
    for p in data['prefixes']:
        a, b = np.array(p['q'])
        np.testing.assert_array_equal(a[[0, -1]], b[[0, -1]])
        if not max(p['travel']):
            np.testing.assert_array_equal(a, b)
            still.add(p['seed'])
        else:
            assert p['first'] in (2, 3) and max(p['peak']) >= 2
    assert still == {155515, 155523}
    primary = [r for r in data['rows'] if r['active'] and r['offer']>=4
               and r['layout'] in ([0, 1, 0], [1, 0, 1])]
    assert len(primary) == 28
    for r in primary:
        t = r['table']['ready']
        weights = np.array(t['initial'][1:])
        matched = np.array([r['layout'][k//2] == r['arm'] for k in t['keys']])
        assert matched.any() and not matched.all()
        if r['seed'] in still:
            assert np.ptp(weights) == 0
        else:
            assert weights[matched].mean() > weights[~matched].mean()
        assert t['hits'] == r['table']['address']['hits']
    assert all(r['before'] == 0 for r in data['desk'])
    assert all(r['optical'] > 0 for r in data['desk'][10:])
