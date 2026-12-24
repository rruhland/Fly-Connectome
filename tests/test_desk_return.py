import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import desk_return as job, desk_return_score as score


def test_state_and_replay_provenance():
    state = json.loads(gzip.decompress(job.STATE.read_bytes()))
    assert state.pop('cpu') > 0
    assert state == job.acquire()
    results = json.loads((job.ROOT/'results.json').read_bytes())
    for p, h in results['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h
    assert results['labels'] == state['labels']
    assert results['retained'] == dict(native=True, clock=False, confidence=False)
    assert not results['transfer']


def test_normalization_and_time_mapping():
    # Only the public three encoders and issued pitch references are present.
    count = 360/4096
    a = np.array([[0, 0, 0], [2, 0, 1], [6, 0, 3], [7, 3, 5]])/10
    b = np.array([[5, 0, 2], [7, 2, 3], [8, 4, 5], [8, 3, 5]])/10
    tape = [dict(encoder=q*10*count, issued=[99, *(u*10*count), -99]) for q, u in zip(a, b)]
    row = dict(prefix=dict(prep=tape[:2]), trace=tape[2:])
    ref = np.vstack([np.zeros(3), b[:-1]])
    d = b-ref
    for rate in (1, 2):
        gram, rhs, n = job.contribution([row, row], 5, rate)
        g, r = np.zeros_like(gram), np.zeros_like(rhs)
        num = 0
        for i in range(4):
            for j in range(i+1, 4):
                h = (j-i)*rate
                if h > 5:
                    continue
                for k in range(3):
                    def state(t):
                        return [rate*(a[t, k]-ref[t, k]), a[t, k]-a[max(t-1, 0), k],
                                d[t-1, k] if t else 0, d[t-2, k] if t > 1 else 0]
                    x = np.array([(ref[j, k]-ref[i, k])/(j-i), *state(j)[:3], *state(i)])
                    g[h-1] += 2*np.outer(x, x)
                    r[h-1] += 2*x*d[i, k]
                    num += 2
        assert num == n
        np.testing.assert_allclose(gram, g, atol=1e-12)
        np.testing.assert_allclose(rhs, r, atol=1e-12)


def test_confidence_does_not_change_mean_or_touch_unobserved_horizons():
    state = json.loads(gzip.decompress(job.STATE.read_bytes()))['roles']
    g, b = map(np.asarray, state['baseline'])
    c, y = map(np.asarray, state['clock'])
    other, z = map(np.asarray, state['confidence'])
    np.testing.assert_array_equal(c, other)
    np.testing.assert_array_equal(g[::2], c[::2])
    np.testing.assert_array_equal(b[::2], y[::2])
    assert not np.allclose(y, z)
    np.testing.assert_allclose(np.linalg.solve(g, b[..., None]),
                               np.linalg.solve(c, z[..., None]), atol=1e-10)


def test_serve_does_not_pay_and_opponent_miss_does_not_erase():
    arm = dict(kind='contact', side=1)
    land = dict(kind='legal_return', side=1)
    feed = dict(kind='legal_return', side=-1)
    points = [dict(card=dict(id=i), events=[feed, arm, land], opening_count=i,
                   closing_count=i+1, placements=dict(delivered=[dict(near_landed=True)]),
                   reason=reason) for i, reason in enumerate(('opponent_miss', 'arm_fault'))]
    game = dict(points=points, returns=2)
    score.recount(game, [])
    points[1]['opening_count'] = 0
    with pytest.raises(AssertionError):
        score.recount(game, [])
    points[1]['opening_count'] = 1
    points[1]['events'] = [feed, land]
    with pytest.raises(AssertionError):
        score.recount(game, [])
