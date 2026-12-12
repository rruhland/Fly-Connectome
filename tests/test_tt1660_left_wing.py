from collections import Counter
from unittest.mock import Mock

from scripts.experimental import tt1660_left_wing as pilot, tt1661_left_generation as generation
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_left_rank_preserves_eligibility_and_scalar_order():
    proof = {'state': [.62, -.402, -1.35, 1.05]}
    upstream = Mock(return_value=(2.1, {'spin': -7.}))
    left = Mock(return_value=proof)
    counts = Counter()
    evaluate = pilot.prefer(upstream, left, 2, counts)
    assert evaluate(None, [-.41], {'leg': 1}, None, 'flight', None) == upstream.return_value
    assert evaluate(None, [.41], {'leg': 2}, None, 'flight', None) == upstream.return_value
    left.assert_not_called()

    key, forecast = evaluate(None, [-.41], {'leg': 2}, None, 'flight', None)
    assert key == (False, 2.1)
    assert forecast == {'spin': -7., 'left_wing_certificate': proof}
    left.assert_called_once_with('flight', 'left')

    left.return_value = None
    upstream.return_value = (.1, {'spin': -2.})
    rival_key, forecast = evaluate(None, [-.42], {'leg': 2}, None, 'flight', None)
    assert key < rival_key == (True, .1)
    assert forecast == upstream.return_value[1]
    assert counts == {'qualified': 2, 'left_certified': 1}

    upstream.return_value = None
    assert evaluate(None, [-.42], {'leg': 2}, None, 'flight', None) is None
    assert left.call_count == 2


def test_paired_physical_witness_preserves_awards_and_unselected_fallback():
    report = _read(pilot.ROOT / 'summary.json')
    paired = pilot.ROOT / 'paired.json.gz'
    assert report['complete'] and report['cases'] == 8
    assert report['protocol'] == _hash(pilot.PLAN)
    assert report['pairs'] == _hash(paired)
    rows = _read(paired)['rows']
    assert pilot.summarize(rows)['roles'] == report['roles']
    assert [role['answers'] for role in report['roles'].values()] == [7, 7]
    assert [role['timed_left'] for role in report['roles'].values()] == [0, 2]
    assert [role['bounce_multiple'] for role in report['roles'].values()] == [7, 5]
    assert [row['case']['launch'] for row in rows if row['impact_changed']] == [3584, 7204]
    for row in rows:
        old, new = row['roles'].values()
        for key in ('prefix', 'actions', 'prefix_controls'):
            assert old[key] == new[key]
        assert all(r['native']['near'] == row['case']['leg'] for r in (old, new))
        assert all(r['clearance']['penetration_samples'] == 0 for r in (old, new))
        if not row['selected_left']:
            for key in ('request', 'events', 'native', 'reply'):
                assert old[key] == new[key]
        for role in (old, new):
            if role['reply'] and role['reply']['timed_left']:
                assert role['reply']['timed_left']['state'][1] <= -.40


def test_sector_generator_receipt_keeps_the_original_on_unqualified_search():
    saved = _read(generation.ROOT / 'receipt.json.gz')
    assert saved['case']['launch'] == 12319
    assert saved['case']['leg'] == 2
    assert saved['counts'] == {'attempted': 1, 'sector_candidates': 0}
    assert not saved['selected']
    for key in ('prefix', 'actions', 'prefix_controls', 'request', 'events', 'native', 'reply'):
        assert saved['baseline'][key] == saved['targeted'][key]
