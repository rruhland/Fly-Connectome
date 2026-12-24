from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import bound_labels as job, bound_labels_score as score


def actor(kind):
    g = np.tile(np.eye(8), (45, 1, 1))
    values = np.zeros((2, 4, 5))
    values[0, 0] = np.array([.4, 1.6, 1., -.6, -.8])
    a = kind(np.ones(5), (g[:, :, 0], g, g[:, :, 0]), values, [2, 4], False)
    return a


def test_same_before_clipping_and_causal_labels():
    original = actor(job.model.Update)
    candidates = {k: actor(job.Update) for k in job.ROLES}
    zero = np.zeros(5)
    u = original(0, zero, zero)
    ref = u.copy()
    ref[1] = 0
    original(1, zero, ref)
    for k, a in candidates.items():
        a.mode = k
        np.testing.assert_array_equal(a(0, zero, zero), u)
        np.testing.assert_array_equal(a.labels[0], u)
        a(1, zero, ref)
        np.testing.assert_array_equal(a.labels[0], ref if k == 'applied' else u)
        np.testing.assert_array_equal(a.last, a.labels[1])
        np.testing.assert_array_equal(a.older, u)
        if k == 'applied':
            np.testing.assert_array_equal(a.gram, original.gram)
            assert not np.array_equal(a.rhs, original.rhs)
        else:
            assert np.flatnonzero(~a.keep[0]).tolist() == ([1] if k == 'omit' else [3])
        a(2, zero, ref+a.last)
        x = np.vstack(((a.r[2]-a.r[0])/2, a.start[2, :3], a.start[0]))
        x[:, ~a.keep[0]] = 0.
        np.testing.assert_allclose(a.gram[1], np.eye(8)+x@x.T)
        np.testing.assert_allclose(a.rhs[1], np.eye(8)[0]+x@a.labels[0])


def test_exact_match_to_original_without_limits():
    for k in job.ROLES:
        original = actor(job.model.Update)
        variant = actor(job.Update)
        variant.mode = k
        ref = np.zeros(5)
        for i in range(5):
            q = ref*.9
            u = original(i, q, ref)
            np.testing.assert_array_equal(variant(i, q, ref), u)
            np.testing.assert_array_equal(variant.rhs, original.rhs)
            np.testing.assert_array_equal(variant.gram, original.gram)
            ref += u


def test_verified_counts_and_contrasts():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    for path, digest in r['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    assert r['counts']['baseline']['clips'] == [0, 395, 386, 0, 0]
    for k in job.ROLES:
        c = r['counts'][k]
        assert c['possible'] == c['fitted']+sum(c['omitted'])
        assert (sum(c['changed']) > 0) == (k == 'applied')
        assert (sum(c['omitted']) > 0) == (k != 'applied')
    r['comparisons'] = {k: v['comparisons'] for k, v in r['tests'].items()}
    assert score.assess(r) == r['tests']
