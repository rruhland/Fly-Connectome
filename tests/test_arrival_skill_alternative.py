import json

import numpy as np

from scripts.continual import arrival_skill_alternative as cycle
from scripts.continual import arrival_skill_alternative_two as alternating


def test_flat_cycle_energy_matches_limit():
    for n in (6, 10, 13):
        for e in (.62, .84):
            out, down, lift = alternating.speeds(n, n, 0., e)
            np.testing.assert_allclose(out, down)
            np.testing.assert_allclose(lift, cycle.required(n, e))


def test_unequal_heights_match_gravity_and_impact():
    n, m, dz = 7, 9, .025
    out, down, lift = alternating.speeds(n, m, dz)
    time = np.array([n, m])/30
    np.testing.assert_allclose(time*out-9.81*time**2/2, [dz, -dz])
    np.testing.assert_allclose(9.81*time-out, down[::-1])
    np.testing.assert_allclose(.62*down+1.62*lift, out)


def test_cycle_closes_after_filter_and_flex():
    p = np.array(json.loads(cycle.PREFIX.read_text())['rows'][0]['params'])
    for model in cycle.MODELS:
        f = cycle.delivery(p, 7, model)
        np.testing.assert_allclose(f.sum(1), 0., atol=1.e-12)
        np.testing.assert_allclose(np.tile(cycle.DURATION, 7)@f, 0., atol=1.e-12)


def test_linear_program_includes_wrapped_steps_and_step_changes():
    p = np.array(json.loads(cycle.PREFIX.read_text())['rows'][0]['params'])
    matrix, rhs, _ = cycle.bounds(p, 6)
    u = np.zeros(18)
    u[:6] = [0, 2, 4, 6, 8, 10]
    assert (matrix@u > rhs).any()
    u[:6] = [0, 1, 1, 0, 0, 4]
    assert (matrix@u > rhs).any()


def test_replay_covers_all_witnesses_and_matches_linearization():
    rows = json.loads((cycle.ROOT/'replay.json').read_text())['rows']
    assert len({(r['seed'], r['period']) for r in rows}) == 4*13
    for r in rows:
        assert r['window']['linear'] <= r['point']['linear']+1.e-7
        for k in ('window', 'point'):
            assert r[k]['error'] < 1.e-7
