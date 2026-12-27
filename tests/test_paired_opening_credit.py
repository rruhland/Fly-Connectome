"""CL1674. Public evidence, action bounds and saved development records."""
import gzip
import json
from itertools import combinations

import numpy as np
import pytest

from scripts.continual import paired_opening_credit as core
from scripts.continual import paired_opening_room as room
from scripts.continual import paired_opening_cover as coverage
from scripts.continual import paired_opening_fixed as fixed


def data(name):
    return json.loads(gzip.decompress((room.ROOT/f'{name}.json.gz').read_bytes()))


def test_order_quantized_receipts_retention_and_truncation():
    m = np.zeros((3, 2, 3, 8))
    m[:, 0, :, 1] = 1.
    m[:, 1, :, 0] = 1.
    du = np.zeros((11, 3))
    du[0, 0] = 3
    q = np.zeros((12, 3))
    q[2:, 0] = 3
    q[10:, :] = 1.e6
    state = core.Evidence(m)
    assert not state.weights().any()
    state.observe(du, q)
    np.testing.assert_allclose(state.weights(), np.tanh(2.))
    state.observe(du*0, q*0)
    np.testing.assert_allclose(state.weights(), np.tanh(1.))
    recent = core.Evidence(m, recent=True)
    recent.observe(du, q)
    recent.observe(du*0, q*0)
    np.testing.assert_array_equal(recent.weights(), np.zeros(3))
    with pytest.raises(ValueError):
        state.observe(du, q[1:])


def test_swap_preserves_actions_and_erasure_reproduces_pooled():
    rng = np.random.default_rng(1674)
    hits = rng.integers(0, 4, (8, 2, 3, 7))
    fit = dict(credit=rng.normal(size=(8, 3, 7)), backed=rng.normal(size=(8, 3)),
               start=rng.normal(size=(8, 4)), revision=rng.normal(size=(8, 9)))
    seeds = np.arange(8)//2
    fit['first_delta'], fit['later_delta'] = core.contrasts(fit, hits, seeds)
    other = fit.copy()
    other['first_delta'], other['later_delta'] = core.contrasts(other, hits[:, ::-1], seeds)
    models = rng.normal(size=(8, 2, 3, 8))
    state, twin = core.Evidence(models), core.Evidence(models[:, ::-1])
    du, q = rng.integers(-2, 3, (9, 3)), rng.integers(-2, 3, (10, 3))
    for m in (state, twin):
        m.observe(du, q)
    for x, y in zip(fit['start'], fit['revision'], strict=True):
        a = core.opening(fit, x, state.weights())
        assert core.opening(other, x, twin.weights()) == a
        assert core.continuation(fit, a, y, state.weights()) == core.continuation(
            other, a, y, twin.weights())
        w = np.zeros(8)
        a = core.opening(fit, x, w)
        assert (a, core.continuation(fit, a, y, w)) == room.screen.choose(fit, x, y, 'flex')


def test_donor_continuation_excludes_every_repeat_of_that_release():
    labels = np.zeros((3, 2, 2, 2))
    labels[:, 0, 1, 1] = 2
    labels[:, 1, 1, 0] = 1
    fit = dict(revision=np.zeros((3, 1)), credit=np.zeros((3, 2, 2)))
    fit['credit'][:2, :, 0] = 100.
    fit['credit'][2, :, 1] = 1.
    delta, _ = core.contrasts(fit, labels, [1, 1, 2])
    np.testing.assert_array_equal(delta[:, 1], [3.8, 3.8, -1.9])


def test_opportunity_and_exact_cover():
    n = np.zeros((2, 2, 2), int)
    n[0, 0, 0] = n[1, 0, 1] = 2
    v = room.choice_value(n)
    assert (v['common'], v['late'], v['separate']) == (2, 4, 4)
    n[1] = n[1, ::-1]
    assert room.choice_value(n)['late'] == 2
    rng = np.random.default_rng(1674)
    for _ in range(12):
        a = rng.random((7, 8)) < .3
        out = coverage.cover(a)
        truth = a.any(1)
        for k in range(out['minimum']):
            assert not any(np.array_equal(a[:, cols].any(1), truth)
                           for cols in combinations(range(8), k))
        np.testing.assert_array_equal(a[:, out['witness']].any(1), truth)
    assert coverage.cover(np.zeros((2, 4), bool))['minimum'] == 0


def test_recount_all_hits_and_first_offer_controls():
    original = {}
    result = data('results')
    for row in result['rows']:
        for name, d in row['table'].items():
            for mm, field in ((45, 'hits'), (40, 'low'), (50, 'high')):
                n = 0
                for v, z, _, t in d['contacts'][1:]:
                    if v <= .05 or z < mm/1000 or t >= row['deadline']:
                        break
                    n += 1
                assert n == d[field]
            if row['offer'] == 0 and name != 'fixed':
                assert d['first_difference'] is None
        if row['arm'] == 'original':
            original[row['seed']] = row['table']['erased']['hits']
    assert len(original) == 48 and sum(original.values()) == 59
    for key in ('switch-original', 'gentle-original'):
        counts = result['stats'][key]
        assert counts['erased']['won'] == counts['recent']['different'] == 0


def test_fixed_room_and_floor_intersections():
    rows = data('room')['rows']
    assert len(rows) == 45
    out = fixed.hindsight(rows)
    assert [out['nominal'][k] for k in ('flex', 'fixed', 'arrival', 'informed')] == [114, 123, 171, 173]
    assert out['floor']['early'].max() == 133 and out['floor']['separate'].max() == 135
    n = np.array([r['grid'] for r in rows])
    assert n.shape == (45, 2, 3, 21, 101)
    assert np.array_equal(n.min((1, 2)).max(2).astype(bool).all(0), np.zeros(21, bool))
    floor = n.min((1, 2)).max(2)
    assert np.flatnonzero((floor > 0).sum(0) == 44).tolist() == [4, 20]
    assert np.array_equal((floor >= 2).sum(0)[[4, 20]], [13, 14])
    shared = n.min((1, 2))
    np.testing.assert_array_equal(((shared > 0).sum(0) == 44).sum(1)[[4, 20]], [72, 72])
    assert [(shared[:, 20, 95] >= k).sum() for k in (1, 2, 3)] == [44, 10, 1]
    assert sum(room.choice_value(g)['late'] for g in n.min(2)) == 162
    assert dict(n=len(rows), **coverage.score(rows)) == data('cover')['groups']['all-None']


def test_inputs_and_fresh_history_reconstruction():
    for name in ('room', 'results', 'fixed', 'cover'):
        p = data(name)['pins']
        assert room.src.pins(list(map(room.Path, p))) == p
    results = data('results')
    by_key = {(r['arm'], r['seed']): r for r in results['rows']}
    assert len(by_key) == 288
    for (arm, seed), row in by_key.items():
        if arm == 'original' and row['offer'] < 2:
            assert by_key['switch_back', seed]['table'] == row['table']
    rerun = data('fixed')
    for row in rerun['rows']:
        arm = ('original', 'exchange')[row['arm']]
        assert by_key[arm, row['seed']]['table']['erased']['timed'] == [
            series[0] for series in row['timed']]
