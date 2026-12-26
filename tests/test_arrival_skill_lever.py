import json

import numpy as np

from scripts.continual import arrival_skill_lever as lever
from scripts.continual.arrival_skill_lever import cycle, PREFIX, TICK


def setups():
    for r in json.loads(PREFIX.read_text())['rows']:
        if r['offer'] == 0:
            yield np.array(r['params'])


def test_absolute_geometric_bound_includes_other_postures():
    rng = np.random.default_rng(1537)
    for p in setups():
        maximum = lever.lengths(p)
        assert np.all(np.diff(maximum) < 0)
        for i in range(40):
            q = p.copy()
            q[1:5] = rng.uniform(-np.pi, np.pi, 4)
            assert (abs(cycle.levers(q))/TICK <= maximum).all()


def test_offset_contributes_rigid_velocity_only():
    p = next(setups())
    op = lever.operators(p, 7)
    center = -cycle.levers(p)/TICK
    speed = cycle.delivery(p, 7, 'filtered')
    for offset in lever.OFFSETS:
        actual = lever.surface(op, center, offset)
        np.testing.assert_allclose(actual-speed, offset*op[1], atol=1.e-12)


def test_signed_posture_and_offsets_are_below_relaxation():
    p = next(setups())
    op = lever.operators(p, 6)
    upper = lever.bound(p, 6, op)
    speed = lever.surface(op, np.array([-.37, .32, -.22]), -.055)
    actual = cycle.optimize(p, 6, speed, 0.)
    assert np.all(upper >= np.array(actual['by_phase'])-1.e-7)
