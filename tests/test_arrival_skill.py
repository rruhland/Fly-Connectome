import json

import numpy as np
import pytest

from scripts.continual import arrival_skill as actor, arrival_skill_balance as energy


def test_design_has_a_one_read_delay():
    u = np.zeros((10, 3))
    u[2:] = [1., 2., -1.]
    x, _ = actor.design(u, np.zeros((11, 3)))
    np.testing.assert_array_equal(x[:2], 0)
    np.testing.assert_array_equal(x[2:9, 1], 2*np.eye(7))
    np.testing.assert_array_equal(x[9], 0)


def test_memory_recovers_distinct_short_responses_across_resets():
    rng = np.random.default_rng(1527)
    target = np.eye(7)[[4, 1, 3]]
    m = actor.Memory()
    for _ in range(16):
        u = np.cumsum(rng.integers(-7, 8, (18, 3)), axis=0)
        x, _ = actor.design(u, np.zeros((19, 3)))
        y = np.vstack([np.zeros(3), np.cumsum((x*target).sum(-1), axis=0)])
        taps = m.observe(u, y)
    np.testing.assert_allclose(taps, target, atol=.025)
    np.testing.assert_array_equal(actor.Memory().cross, 36*actor.PRIOR)


def test_bad_read_leaves_memory_unchanged():
    m = actor.Memory()
    before = m.gram.copy()
    with pytest.raises(ValueError):
        m.observe(np.zeros((3, 3)), np.full((4, 3), np.nan))
    np.testing.assert_array_equal(before, m.gram)


def test_rate_policy_matches_single_row_and_respects_limits():
    w = np.random.default_rng(1234).normal(size=(5, actor.WIDTH))
    state = actor.activation(.15, np.array([1, -12, 4]), np.stack([actor.PRIOR]*5))
    u, v = np.full((5, 3), 4), np.tile([-7, 8, 0], (5, 1))
    out = actor.policy(w, state, u, v)
    for i in range(len(w)):
        one = actor.policy(w[i:i+1], (state[0][i:i+1], state[1][i:i+1]), u[i:i+1], v[i:i+1])
        np.testing.assert_allclose(out[i], one[0])
    step = actor.limit(out*60, v, 4)
    assert abs(step).max() <= 8 and abs(step-v).max() <= 4


def test_energy_split_reverses_with_role_order():
    pair = np.zeros((2, 3, 5))
    pair[:, 1, 1] = [.06, .07]
    pair[:, 2, 0] = [.21, .27]
    pair[:, 2, 4] = [.02, .04]
    a = energy.contributions(pair)['terms']
    np.testing.assert_allclose(np.negative(a), energy.contributions(pair[::-1])['terms'])
    assert a[0] > 0 and a[1] > 0 and a[2] < 0


def test_screen_control_and_association():
    doc = json.loads((energy.ROOT/'results.json').read_text())
    info = doc['screen']['summary']
    assert info['hits'][0][0] == 26 and info['weak_pairs'][0][0] == 3
    for r in doc['screen']['rows']:
        if r['offer'] == 0:
            assert r['pitch'][1] == r['pitch'][4]
        if r['ratio'] >= actor.LIMIT:
            assert all(u == r['pitch'][0] for u in r['pitch'])
    assert not info['advance']
