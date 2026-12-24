import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import plain_update as job, plain_update_score as score


def test_table_only_fixed_confidence_and_identical_initial_mean():
    original = json.loads(gzip.decompress(job.ORIGINAL.read_bytes()))
    c, g, b = job.prior('baseline', original)
    init, h, y = job.prior('fixed', dict(roles=dict(baseline=(g, b))))
    np.testing.assert_array_equal(init, c)
    np.testing.assert_allclose(np.linalg.solve(h, y[..., None])[..., 0], c, atol=1e-10)
    expected = np.diag([0., .5, .5, 0., .5, .5, 0., 0.])
    np.testing.assert_allclose(h-g, np.broadcast_to(expected, h.shape))


def test_count_and_conditional_effect():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k, v in r['pins'].items())
    for k, d in r['diagnosis'].items():
        assert d['shares'] == score.fractions(d)
        assert d['shares']['n']['total'] == d['identities'][0]['n'] + (
            0 if k == 'frozen' else 5*(8+r['summary'][k]['total']))
    assert r['first']['uniform'] == r['first']['fixed'] == r['first']['baseline'] == r['first']['frozen']
    r['comparisons'] = {k: v['comparisons'] for k, v in r['tests'].items()}
    assert score.assess(r) == dict(tests=r['tests'], transfer=False)
    assert all(pair['without_best'] < 0 for pair in r['comparisons']['uniform'].values())
