from collections import Counter

import numpy as np

from scripts.experimental.tt393_reward_direct import Router, Values


def fresh(enabled=True):
    r = Router.__new__(Router)
    r.counts = Counter()
    r.active = None
    r.far_owed = False
    r.chosen = 0
    r.clock = 10
    r.hook_cpu_s = 0.
    r.values = Values(learn=enabled)
    return r


def decision(r, action):
    r.chosen = action
    r.active = dict(tick=2, action=action, context=[0.]*11, outcome=None)


def test_only_verified_real_receives_train_route_values():
    r = fresh()
    r.feedback([('legal_return', 1)])  # Original outgoing feed, not an arm return.
    assert r.values.records == []
    decision(r, 1)
    r.feedback([('point', 1)])  # No real far delivery in this case.
    assert r.values.records == []
    r.feedback([('legal_return', -1), ('legal_return', 1)])
    decision(r, 0)
    r.feedback([('legal_return', -1), ('point', -1)])
    assert [(v['action'],v['reward']) for v in r.values.records] == [(1,1),(0,0)]
    assert r.values.probability(np.zeros(11))[1] > .5


def test_known_censor_does_not_make_negative_label():
    r = fresh()
    decision(r, 1)
    r.feedback([('legal_return', -1), ('timeout', None), ('point', None)])
    assert r.values.records == []
    assert r.active['outcome'] is None


def test_blank_frozen_actor_observes_but_does_not_admit_any_labels():
    r = fresh(enabled=False)
    decision(r, 1)
    r.feedback([('legal_return', -1), ('legal_return', 1)])
    assert r.counts['pupil_paid'] == 1
    assert r.values.probability(np.zeros(11))[1] == .5
