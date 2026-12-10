from unittest.mock import patch

from scripts.experimental import tt575_fresh_fault_credit as trial


def test_paid_only_keeps_a_paid_shot_with_a_following_fault():
    won = dict(legal=1.0, following=None, target=1.)
    paid_then_fault = dict(legal=1.0, following=0.0, target=1.)
    direct_fault = dict(legal=0.0, following=None, target=0.)
    learner = object.__new__(trial.Paid)
    with patch.object(trial.O.Experience, 'update', autospec=True) as original:
        learner.update([direct_fault, won, paid_then_fault])
    original.assert_called_once_with(learner, [won, paid_then_fault])


def test_compare_separates_no_playable_opening_from_paid_loss():
    rows = [
        {'a': dict(score=0, opening=None), 'b': dict(score=4, opening=True)},
        {'a': dict(score=0, opening=False), 'b': dict(score=1, opening=True)},
        {'a': dict(score=2, opening=True), 'b': dict(score=0, opening=False)},
    ]
    z = trial.compare(rows, 'a', 'b')
    assert [z[k] for k in ('longer', 'shorter', 'tied')] == [1, 2, 0]
    assert z['missed_previously_paid_opening'] == 1
    assert z['repaired_opening'] == 1


def test_sealed_fresh_course_and_carry_do_not_reuse_tt571_release_or_flight():
    p = trial.check()
    source = trial.C.A.check()
    current = p['deck']
    assert len(current['assessment']) == 24
    assert len(current['continuation_ids']) == 16
    assert [c['exposure'] for c in current['assessment']] == ['compact', 'lateral'] * 12
    for earlier in source['deck'].values():
        assert set(current['fingerprints']).isdisjoint(earlier['fingerprints'])
        assert set(current['fingerprints'].values()).isdisjoint(earlier['fingerprints'].values())
    assert len(p['original_retained_labels']) == 12
