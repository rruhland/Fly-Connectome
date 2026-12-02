from types import SimpleNamespace

import numpy as np

from scripts.experimental.tt384_robust_lease import Lease, MP


class Actor:
    def __init__(self, decisions):
        self.decisions = decisions
        self.notes = []
        self.best = None
        self.lease = 5
        self.tick = -99

    def step(self, tick, eye, x, q, ref, base):
        if x is not None and x[4] > .9:
            self.best = None
            return base
        if tick in self.decisions:
            vote, wanted, delay = self.decisions[tick]
            self.notes.append(dict(chosen='test' if wanted is not None else None,
                                   robust=vote, contact_delay_s=delay * MP.DT))
            if wanted is not None:
                self.best = np.full((21, 6), wanted)
                self.tick = tick
        if self.best is not None and self.tick <= tick < self.tick + self.lease:
            return self.best[tick - self.tick]
        return base


def fixture(seq):
    actor = Actor(seq)
    lease = Lease(actor, np.ones(6), -np.ones(6), np.ones(6))
    zeros = np.zeros(6)
    def step(t, *, outward=False, zero=0.):
        x = np.array([0, 0, 0, 0, 1. if outward else -1., 0])
        return lease(t, SimpleNamespace(), x, zeros, zeros, np.full(6, zero))
    return actor, lease, step


def test_commit_exact_goals_across_weak_and_empty_search_until_impact():
    actor, lease, step = fixture({0: (2, .5, 7.25), 5: (1, -.5, 3), 6: (0, None, 0)})
    assert all(np.array_equal(step(t), np.full(6, .5)) for t in range(9))
    assert np.array_equal(step(9), np.zeros(6))
    assert actor.tick == 0
    assert [x['category'] for x in lease.records] == ['weak_1', 'empty_search', 'between_searches', 'between_searches']
    assert lease.counts['changed_controls'] == 4


def test_strong_replacement_outbound_and_horizon_are_hard_stops():
    _, lease, step = fixture({0: (2, .5, 8), 5: (2, -.5, 500)})
    assert np.all(step(0) == .5)
    assert np.all(step(5) == -.5)
    assert lease.plan.stop == 26
    assert np.all(step(6, outward=True) == 0.)
    assert lease.plan is None
    assert np.all(step(7) == 0.)


def test_unchanged_wire_does_not_override_the_stock_warm_state():
    actor, lease, step = fixture({0: (2, .9, 8), 5: (1, 1., 8)})
    step(0)
    step(5)
    assert actor.tick == 5
    assert lease.records[-1]['changed'] is False
