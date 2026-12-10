import json

import numpy as np

from scripts.experimental import tt557_continuing_actor as actor
from scripts.experimental import tt557_online_course as course


def window(tick, noise=None):
    return dict(t=tick, epochs=[dict(feature=[1.] + [.13] * (actor.D - 1),
                                     noise=[1., -.6, .4, -.2, 0.] if noise is None else noise)])


def test_credit_uses_only_public_awards_including_unanswered_winner():
    windows = [window(30), window(105), window(180), window(235)]
    point = dict(counted_times=[1, 2, 4], reason='opponent_fault', point_end=5.)
    assigned = actor.settle(point, windows)
    assert [w['actual_credit'] for w in assigned] == [[1., 1., 1.], [1., 1.]]
    assert [w['public_interval'] for w in assigned] == [0, 1]
    assert windows[2]['disposition'] == windows[3]['disposition'] == 'ambiguous_only_not_learned'
    winner = actor.settle(dict(counted_times=[4.], reason='opponent_fault', point_end=5.),
                          [window(180)])[0]
    assert winner['actual_credit'] == [1.]
    assert winner['objective'] == 1.


def test_a_real_final_arm_fault_earns_zero_but_an_absent_feed_does_not():
    windows = [window(34), window(90)]
    point = dict(counted_times=[1.], reason='arm_fault', point_end=2.)
    rows = actor.settle(point, windows)
    assert [w['actual_credit'] for w in rows] == [[1., 0.], [0.]]
    no_feed = dict(counted_times=[], reason='no_playable_feed', point_end=5.)
    assert actor.settle(no_feed, [window(35)]) == []


def test_one_actual_point_moves_coefficients_and_state_can_carry_exactly():
    point = dict(counted_times=[1.], reason='arm_fault', point_end=2.)
    states = [actor.State(), actor.State()]
    anchors = np.ones((4, actor.D))
    for s in states:
        assert s.update(actor.settle(point, [window(30), window(90)]), anchors)['step'] > 0.
        assert s.steps == 1 and s.n == 2
    assert states[0].dump() == states[1].dump()
    assert actor.State(json.loads(json.dumps(states[0].dump()))).dump() == states[0].dump()
    assert states[0].dump() != actor.State().dump()
    assert np.max(np.abs(anchors @ states[0].W.T)) <= .055 + 1.e-10


def test_untrained_frozen_is_exact_and_matching_public_epochs_draw_shared_noise(monkeypatch):
    class DummyBase:
        def __init__(self, mode):
            assert mode == 'phased'

        def command(self, *_):
            return np.r_[np.full(5, .1), .02]

    monkeypatch.setattr(actor, 'BASE', DummyBase)
    state = actor.State()
    args = (state.W, 78783, 0, np.eye(5))
    learned = [actor.Actor(*args, True), actor.Actor(*args, True)]
    stock = actor.Actor(*args, False)
    q, ref, stride, lo, hi = np.zeros(6), np.zeros(6), np.ones(6), -np.ones(6), np.ones(6)
    x = np.array([0., -.51, .91, 0., -3., .2])
    for _ in range(4):
        first, second = [a.command(x, q, ref, stride, lo, hi) for a in learned]
        fixed = stock.command(x, q, ref, stride, lo, hi)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(fixed, np.r_[np.full(5, .1), .02])
        assert np.max(np.abs(first - fixed)) > .02
        assert first[-1] == fixed[-1]
    assert [e['t'] for e in learned[0].windows[0]['epochs']] == [0, 3]


def test_public_revision_preserved_the_original_roster_and_random_tickets():
    # The compatibility test is that the roster is unchanged, not that the rejected
    # simulator-contact scorer was valid.
    p = course.check()
    q = json.loads((course.ROOT / 'prototype-contact-label/protocol.json').read_text())
    for k in ('assessment', 'continuation_ids', 'continuation_decks', 'shots',
              'noise_seeds', 'retention', 'final_indices', 'whitening'):
        assert p[k] == q[k]
    all_ids = [x['id'] for x in p['assessment']] + p['continuation_ids']
    assert len(all_ids) == len(set(all_ids)) == 96 + 48
    assert all(i % 16 != 0 for i in all_ids)
    assert p['final_indices'] == list(range(72, 96))
