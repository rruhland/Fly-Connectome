from collections import Counter

import numpy as np

from scripts.experimental.tt261_sector_opponent import BOUNDS, SECTORS, atlas, draw, sector_for


def test_sector_weights_and_separate_streams():
    c = dict(seed=80, reply_seed=75)
    d = dict(c, reply_seed=83)
    assert draw(c, 0) == draw(d, 0)
    assert draw(c, 1) != draw(d, 1)
    full = Counter(sector_for(c, j) for j in range(2500))
    assert set(full) == set(SECTORS)
    assert abs(full['core'] / 2500 - .40) < .04
    assert all(abs(full[k] / 2500 - .15) < .04 for k in SECTORS[1:])
    for sec in SECTORS[1:]:
        fixed = dict(c, commission_sector=sec)
        goal = np.asarray(draw(fixed, 0))
        lo, hi = np.asarray(BOUNDS[sec]).T
        assert np.all((goal[:3] > lo) & (goal[:3] < hi))
        assert sector_for(fixed, 4) == sector_for(c, 4)


def test_high_geometry_requires_own_sector_arrival_and_same_phase():
    a = atlas()
    rows, centers, *_ = a.sectors['high']
    lo, hi = np.asarray(BOUNDS['high']).T
    idx = next(i for i,p in enumerate(centers) if np.all((p > lo + .010) & (p < hi - .010)))
    p, v = centers[idx], np.array([0., -3.4, 0.])
    path = np.array([np.r_[.64, p - .002 * v, v], np.r_[.644, p + .002 * v, v]])
    assert a.screen(path, 'high', witness_index=idx) is not None
    assert a.screen(path, 'right') is None
    assert a.screen(path, 'high', [p[0] + .14, p[1], p[2]]) is None
    path[:, 0] -= .3
    assert a.screen(path, 'high', witness_index=idx) is None
    assert a.screen(path, 'high', timing=False, witness_index=idx) is not None


def test_native_refinement_receipt_distinguishes_support_from_aim_accuracy():
    from scripts.experimental.tt261_sector_outcomes import OUT
    from scripts.experimental.tt4_transfer_trial import _read

    result = _read(OUT)['groups']
    old = result['reissued']['sectors']['high']
    fresh = result['fresh']['sectors']['high']
    assert (old['before_legal'], old['after_legal'], old['after_exact_contract']) == (1, 2, 2)
    assert (fresh['before_legal'], fresh['after_legal'], fresh['after_exact_contract']) == (0, 1, 0)
    assert fresh['after_same_patch_without_aim_gate'] == 1
    excess = result['fresh']['edge'][0]['xyz_threshold_excess_m']
    assert .001 < excess[1] < .002
    assert excess[0] == excess[2] == 0.
