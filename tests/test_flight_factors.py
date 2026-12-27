import gzip
import json

import numpy as np
import pytest

from scripts.continual import flight_factors as f, flight_factors_common as common


def test_intervention_holds_launch_position_and_vertical_fall():
    original = np.arange(142, dtype=float)
    original[107] = 1
    other = np.ones_like(original)
    p = f.launch(original, other, -other)
    np.testing.assert_allclose(p[115:118]-p[118:121]/30, original[115:118]-original[118:121]/30)
    np.testing.assert_array_equal(p[118:120], 1)
    np.testing.assert_array_equal(p[138:141], -1)
    np.testing.assert_array_equal(p[120:138], original[120:138])
    np.testing.assert_array_equal(f.launch(original, original, original), original)


def test_additive_factors_and_interaction():
    v, s = np.meshgrid([-1., 1.], [-2., 2.], indexing='ij')
    y = np.stack([[v+s+v*s+j for j in [-1, 1]]]*3)
    r = f.decompose(y)
    assert r['variance'] == pytest.approx(dict(setup=0., context=1., spin=4.,
                                               velocity=1., interaction=4.))
    assert r['rmse']['with_velocity'] == pytest.approx(np.sqrt(8))


@pytest.mark.parametrize('panel', ['1736', '1737'])
def test_product_contains_every_local_pair(panel):
    def extract(name):
        return json.loads(gzip.decompress((f.ROOT/name).read_bytes()))['data'][panel]
    base, full = extract('results.json.gz'), extract('common.json.gz')
    for mode in ('prior', 'both'):
        rows = full[mode]['rows']
        assert common.stats(rows) == full[mode]['stats']
        for j, r in enumerate(rows):
            k = 6*(j//6)
            for field in ('y', 'powers', 'high'):
                np.testing.assert_array_equal(np.array(r[field])[k:k+6, k:k+6],
                                              base['rows'][j][mode][field])
