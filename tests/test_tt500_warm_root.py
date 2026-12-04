"""Check the ablation's candidate budget and basic cold-search control."""
from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt500_warm_root as experiment


class FakePlayer:
    def __init__(self, warm, donors=8):
        self.engine = SimpleNamespace(sync=lambda: True, bounced=True)
        self.priors = SimpleNamespace(priors=self.prior)
        self.variant = "elastic"
        self.budget = 28
        self.best = self.goal(.22) if warm else None
        self.tick = 1
        self.lease = 5
        self.rng = np.random.default_rng(4117)
        self.diag = {k: 0 for k in ("searches", "search_cpu_s", "contact_trials",
                                    "legal_trials", "accepted", "robust_accepted")}
        self.notes, self.tt500_replacements, self.trials = [], [], []
        self.donors = donors

    @staticmethod
    def goal(value):
        return np.full((21, 6), value)

    def prior(self, x, q, ref, limit):
        return [(self.goal(.01 * i), True) for i in range(1, min(limit, self.donors) + 1)]

    def trial(self, goals, *, long=False, traces=False):
        self.trials.append((long, traces, [g.copy() for g in goals]))
        n = len(goals)
        return (np.linspace(0., 1., n), np.ones(n, dtype=bool), list(range(n)),
                np.zeros((n, 13)), np.ones((n, 9)))

    def pupil_prior(self, trace, base):
        return self.goal(0.)

    def transport(self, trace, *, face=False):
        return self.goal(.3 if face else .4)

    @staticmethod
    def robust(goals, rank, loss):
        return int(rank[0]), 2, float(loss[0])


def perform(warm, donors=8):
    stock, veto = FakePlayer(warm, donors), FakePlayer(warm, donors)
    args = 6, np.array([0., -1., 1., 0., -3., 0.]), np.zeros(6), np.zeros(6), np.zeros(6)
    experiment.STOCK(stock, *args)
    experiment.edited_search()(veto, *args)
    assert stock.lease == veto.lease == 5
    assert [(a, b, len(g)) for a, b, g in stock.trials] == [
        (a, b, len(g)) for a, b, g in veto.trials]
    return stock, veto


def test_active_root_removal_preserves_main_and_forced_long_screen_slots():
    stock, veto = perform(True)
    assert veto.tt500_replacements == [(6, "credited_tt500")]
    assert np.array_equal(stock.trials[0][2][1], FakePlayer.goal(.22))
    assert np.array_equal(veto.trials[0][2][1], FakePlayer.goal(.08))
    assert np.array_equal(veto.trials[2][2][1], FakePlayer.goal(.08))
    assert np.array_equal(stock.trials[0][2][2:], veto.trials[0][2][2:])


def test_when_no_warm_root_search_has_identical_goals():
    stock, veto = perform(False)
    assert not veto.tt500_replacements
    assert stock.notes == veto.notes
    for (_, _, a), (_, _, b) in zip(stock.trials, veto.trials, strict=True):
        assert np.array_equal(a, b)


def test_when_eighth_donor_absent_only_raw_placeholder_fills_slot():
    _, veto = perform(True, 7)
    assert veto.tt500_replacements == [(6, "field_tt500")]
    assert np.array_equal(veto.trials[0][2][1], FakePlayer.goal(0.))
