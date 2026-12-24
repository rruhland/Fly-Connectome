import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import equal_action as job, equal_action_score as score


def test_response_pairing_does_not_change_marginals():
    rng = np.random.default_rng(873)
    u = rng.normal(size=(2, 12, 3))
    q = rng.integers(-80, 80, size=(2, 6, 12, 3))
    np.testing.assert_allclose(job.penalty(u, q[:, [0]*6], 4), 0, atol=1e-24)
    p, s = [job.penalty(u, q, 4, shift) for shift in (False, True)]
    np.testing.assert_allclose(p[:, :4, :4], s[:, :4, :4])
    np.testing.assert_allclose(p[:, 4:, 4:], s[:, 4:, 4:])
    assert not np.allclose(p[:, :4, 4:], s[:, :4, 4:])
    np.testing.assert_array_equal(p[:, [0, 3, 6, 7]], 0)
    np.testing.assert_allclose(job.penalty(u, q+10, 4), p, atol=1e-12)


def test_executions_and_precision():
    state = json.loads(gzip.decompress(job.STATE.read_bytes()))
    state.pop('cpu')
    assert state == job.acquire()
    assert state['shape'] == [28, 6, 105, 3]
    original = json.loads(gzip.decompress(job.table.ORIGINAL.read_bytes()))
    g, b = map(np.asarray, original['roles']['baseline'])
    for k, pair in state['roles'].items():
        h, d = map(np.asarray, pair)
        np.testing.assert_allclose(np.trace(h-g, axis1=1, axis2=2), state['trace'], atol=1e-8)
        if k == 'precision':
            np.testing.assert_array_equal(h, state['roles']['paired'][0])
            np.testing.assert_allclose(np.linalg.solve(h, d[..., None]),
                                       np.linalg.solve(g, b[..., None]), atol=1e-10)
        else:
            np.testing.assert_array_equal(d, b)


def test_decision_includes_opening_and_continued_motion():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    for path, digest in r['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    assert score.assess(r) == dict(tests=r['tests'], passed=False)
    assert not r['tests']['paired']['play']
    assert not r['tests']['shift']['reversals']
    assert all(r['tests']['precision'].values())
    for k, v in r['summary'].items():
        assert v['complete'] == len(v['scores']) == 8
        assert sum(v['scores']) == v['total']
        assert r['position'][k] == score.prior.aggregate(r['openings'][k], 'position')
    r['movement']['paired']['position']['reversals_per_s'] = 100
    assert not score.assess(r)['tests']['paired']['whole']
