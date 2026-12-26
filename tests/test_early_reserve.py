import json

import numpy as np
import pytest

from scripts.continual import early_reserve as job


def test_coefficients_match_increment_convolution():
    gains = np.random.default_rng(1596).normal(size=(3,8))
    v = np.random.default_rng(1597).integers(0,4,size=(10,3))
    a,b = job.vectors(gains)
    assert np.allclose([a@v.ravel(),b@v.ravel()], job.forward(v,gains))


def test_travel_needs_braking():
    v = np.zeros((10,3))
    v[:3] = [6,6,7]
    with pytest.raises(AssertionError):
        job.validate(v, [-14]*3)


def test_archived_solutions():
    report = json.loads((job.ROOT/'results.json').read_text())
    _,models = job.src.recording({})
    for row in report['cases'].values():
        if row['status']:
            continue
        v = -np.array(row['increments'])
        assert job.validate(v,row['origin'])==row['cost']
        for k,expected in row['effects'].items():
            y,s = job.forward(v,models[k])
            assert np.allclose([y,s],expected)
            if row['target'] is not None:
                assert abs(y-row['target'])<=5 and s>row['speed']
    assert len(report['offers'])==53


def test_no_travel_no_lift():
    model = np.ones((3,8))*.125
    assert job.solve([-34]*3,dict(flat=model),20,50)['status']==2
