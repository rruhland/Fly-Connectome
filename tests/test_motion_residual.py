import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import motion_residual as job, motion_residual_score as score


def test_only_motion_orthogonal_to_command_history_survives():
    rng = np.random.default_rng(654)
    x = rng.standard_normal((300, 8))
    y = rng.standard_normal(300)
    u = x[:, job.COMMAND]
    z, r = job.remove_commands(x, y)
    np.testing.assert_array_equal(z[:, job.COMMAND], 0)
    np.testing.assert_allclose(u.T@z, 0, atol=1e-12)
    np.testing.assert_allclose(u.T@r, 0, atol=1e-12)
    altered = x.copy()
    altered[:, job.BODY] += u @ rng.standard_normal((4, 4))
    v, e = job.remove_commands(altered, y+u@rng.standard_normal(4))
    np.testing.assert_allclose(e, r, atol=1e-12)
    np.testing.assert_allclose(v, z, atol=1e-12)
    _, error = job.remove_commands(x, 2*x[:, 0]-x[:, 3])
    np.testing.assert_allclose(error, 0, atol=1e-12)


def test_first_two_exact_and_shared_precision():
    state = json.loads(gzip.decompress(job.STATE.read_bytes()))
    state.pop('cpu')
    assert state == job.acquire()
    original = json.loads(gzip.decompress(job.desk.STATE.read_bytes()))
    assert sum(r['n'] for r in state['exposure']) == original['labels']['native']
    assert max(r['residual'] for r in state['exposure'][:2]) < 1e-20
    assert state['exposure'][2]['residual'] > 0
    g, b = map(np.asarray, original['roles']['baseline'])
    m, v = map(np.asarray, state['roles']['residual'])
    np.testing.assert_array_equal(m[:, job.COMMAND], g[:, job.COMMAND])
    np.testing.assert_array_equal(v[:, job.COMMAND], b[:, job.COMMAND])
    for k, pair in state['roles'].items():
        h, d = map(np.asarray, pair)
        np.testing.assert_array_equal(h[:2], g[:2])
        np.testing.assert_array_equal(d[:2], b[:2])
        if k == 'omit':
            for after, before in zip(pair, original['roles']['native']):
                np.testing.assert_array_equal(after[2:], before[2:])
        else:
            np.testing.assert_array_equal(h, m)
            if k == 'confidence':
                np.testing.assert_allclose(np.linalg.solve(h, d[..., None]),
                                           np.linalg.solve(g, b[..., None]), atol=1e-10)
            if k == 'rotated':
                assert not np.allclose(v, d)


def test_no_credit_for_less_motion_or_more_turns():
    baseline = dict(median=2, total=16, zeros=0)
    original = dict(speed=100, jerk_per_speed=500, reversals=21)
    for k, key, value in [('speed', 'speed', 89), ('jerk', 'jerk_per_speed', 551),
                          ('reversals', 'reversals', 24)]:
        result = score.retention(baseline, baseline, {**original, key: value}, original)
        assert not result[k] and sum(result.values()) == 3


def test_opening_and_replay_records():
    results = json.loads((job.ROOT/'results.json').read_bytes())
    for p, h in results['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h
    for k, rows in results['openings'].items():
        assert len(rows) == 8
        for signal in ('position', 'reference'):
            assert results[signal][k] == score.aggregate(rows, signal)
