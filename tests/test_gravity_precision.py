import gzip
from hashlib import sha256
import json
from math import radians, tan
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import gravity_precision as fit
from scripts.continual.gravity_precision_segments import SAVE, OUT


def test_analytic_horizontal_budget_endpoints_and_shift():
    t = np.array([0., .033, .070, .115, .148, .17])
    y = 4905.*t**2 - 500*t + 52.
    x = -tan(radians(7.))*y + 21. - 81*t
    data = fit.precision(t, x, y)
    assert data['angle'] == pytest.approx(7.)
    assert data['error'] < 1.e-10
    for key in ('lo', 'hi'):
        residual = fit.detrend(t, x+tan(radians(data[key]))*y)
        assert np.mean(residual**2) == pytest.approx(4.)
    assert fit.precision(t, x+9*t-3., y-83*t+11.) == pytest.approx(data)
    assert fit.precision(t, x, t*8.) is None


def test_accelerating_face_creates_apparent_roll():
    t = np.arange(7)/30.
    x, y = 40.*t, 4905.*t*t-705*t
    apparent = fit.precision(t, x-tan(radians(5.))*4905*t*t, y)
    assert fit.precision(t, x, y)['angle'] == pytest.approx(0.)
    assert apparent['angle'] == pytest.approx(5.)
    assert apparent['error'] < 1.e-10
    with pytest.raises(ValueError):
        fit.precision(t[::-1], x, y)


def test_impossible_and_short_windows():
    t = np.arange(5)
    data = fit.precision(t, [0., 0., 11., 0., 0.], t*t, budget=.01)
    assert data['lo'] is data['hi'] is None
    assert fit.measure([], [], []) == {'n':0}


def test_public_support_and_matched_sensor_comparisons():
    a = json.loads(gzip.decompress(OUT.read_bytes()))
    b = json.loads(SAVE.read_bytes())
    for study in (a, b):
        for p, digest in study['pins'].items():
            if ':' not in p:
                assert sha256(Path(p).read_bytes()).hexdigest() == digest
    desk = a['desk']
    assert desk['kept']['down']['relative']['supported'] == 0
    assert desk['kept']['arc']['relative']['supported'] == 2
    lo, hi = desk['raw']['down']['relative']['intersection']
    assert hi-lo > 2.
    assert a['stats']['all']['shared_full']['within'] == 52
    assert a['stats']['all']['shared_relative']['within'] == 0
    assert sum(r['over'] for r in b['stress'].values()) == 11
    assert b['stats']['rebound']['shared'] == 67
