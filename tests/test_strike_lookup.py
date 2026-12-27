import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import strike_lookup as study


def test_lesson_prediction_direction_and_axis_isolation():
    m = study.Memory()
    x = np.zeros(600)
    assert not m.propose(x).any()
    m.teach(x[:24], np.array([[1., 0., 0.]]), np.array([[3., 0., 0.], [4., 0., 0.]]))
    bank = m.propose(x)
    np.testing.assert_array_equal(bank[1], bank[3])
    np.testing.assert_array_equal(bank[4], -bank[3])
    assert bank[3,0] > 0 and np.count_nonzero(bank[3]) == 1
    x[1] = 1.
    bank = m.propose(x)
    assert bank[1,0] > bank[3,0] > 0
    np.testing.assert_array_equal(bank[:,24:], np.zeros((5,576)))


def test_capacity_and_no_inactive_write():
    m = study.Memory()
    for i in range(134):
        m.teach(np.full(24,i), np.zeros((1,3)), np.zeros((2,3)))
    assert len(m.rows) == 128 and m.rows[0][0][0,0] == 6
    d = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    assert study.base.src.pins(list(map(Path, d['pins']))) == d['pins']
    n = 0
    for row in d['rows']:
        assert row['support'] == min(n, 128)
        n += int(row['mae'] is not None)
        q = np.array(row['initial'])
        np.testing.assert_allclose(q[3]+q[4], 2*q[0], atol=1.e-12)
    assert n == d['stats']['all']['measured']


def test_same_readouts_and_movement_as_independent_conditioning():
    d = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    z = json.loads(gzip.decompress((study.ref.ROOT/'results.json.gz').read_bytes()))
    j = z['roles'].index('generic')
    for r, old in zip(d['rows'][:120], z['rows'], strict=True):
        assert old['seed'] == r['seed']
        assert old['initial'][j] == r['initial'][0]
        assert old['pitch'][j] == r['pitch'][0]
        assert old['hits'][j] == r['hits'][0]
