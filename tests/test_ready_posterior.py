import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import ready_posterior as p


def bodies():
    models = np.zeros((2,3,8))
    models[0,:,0] = 1.
    models[1,:,3] = 1.
    return models


def test_unchanged_preparation_does_not_distinguish_models():
    library = p.Prepared(bodies())
    library.preparation = (np.zeros((5,3)),np.zeros((5,3)))
    library.start()
    np.testing.assert_allclose(library.posterior,[.3,.4,.3])
    np.testing.assert_allclose(library.p,.5)


def test_delayed_motion_identifies_a_change_before_the_first_write():
    library = p.Prepared(bodies())
    library.last = np.tile([.999,.001],(3,1))
    library.bank = [library.last]
    x = np.zeros((10,3))
    x[0] = 9.
    y = np.zeros_like(x)
    y[3:] = 9.
    library.preparation = x,y
    library.start()
    assert library.posterior[0]>.99
    assert np.min(library.p[:,1])>.99


def test_missing_measurements_do_not_enter_trial():
    with pytest.raises(ValueError):
        p.evidence(bodies().transpose(1,0,2),np.zeros((6,3)),np.ones((5,3)))


def test_change_and_return_gates():
    d = json.loads(gzip.decompress(Path('artifacts/cl1850_ready_posterior/results.json.gz').read_bytes()))
    for k in ('change','back'):
        assert d['stats']['sim'][k]['omit'][1]>0
    r = d['stats']['original']['change']
    assert r['early'][0]>r['prior'][0]
