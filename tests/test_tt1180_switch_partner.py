"""Regression tests for the opt-in switch partners and physical receipts."""
from unittest.mock import patch

import numpy as np
import pytest

from scripts.experimental import tt1180_switch_partner as switch, tt1181_switch_replay as replay
from scripts.experimental import tt1182_early_partner as early, tt1183_switch_reach as evidence
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_draw_is_conditional_and_reproducible():
    left = dict(xyz=[-.32, -1.1, .89], velocity=[-.45, -2.7, 0.])
    right = dict(xyz=[.32, -1.1, 1.22], velocity=[.45, -4.5, 0.])
    args = [0., -1.55, 1.], [.12, 3.85, 1.]
    card = dict(reply_seed=558, seed=10)
    draws = []
    for leg in range(1, 61):
        new = switch.draw(card, leg, left, *args)
        assert new == switch.draw(dict(card, index=50, exposure='compact'), leg, left, *args)
        assert early.draw(card, leg, left, *args)[:2] == new[:2]
        draws.append([new, switch.draw(card, leg, right, *args)])
    values = np.array(draws)
    assert len(set(values[:, 0, 0])) == len(draws)
    assert .6 < np.mean(values[:, 0, 0] > 0) < 1.
    assert .6 < np.mean(values[:, 1, 0] < 0) < 1.
    assert np.any(values[:, 0, 3] != values[:, 1, 3])
    changes = [[switch.draw(card, leg, None, args[0], [vx, 3., .2]) for leg in range(1, 61)]
               for vx in (-1.5, 1.5)]
    assert np.mean(np.array(changes[0])[:, 0]) > np.mean(np.array(changes[1])[:, 0])


def test_opt_in_restores_partner_and_draw_after_error():
    arena = type('Arena', (), {'partner': object()})()
    original = arena.partner, switch.plan.DRAW, switch.reach.draw, switch.draw, switch.PROFILE
    with patch.object(switch, 'Partner', return_value=object()):
        with pytest.raises(RuntimeError, match='stop'):
            with early.enabled(arena):
                assert arena.partner is not original[0]
                assert switch.PROFILE == early.PROFILE
                raise RuntimeError('stop')
    assert original == (arena.partner, switch.plan.DRAW, switch.reach.draw, switch.draw, switch.PROFILE)


def test_alternatives_on_historical_physical_prefixes():
    summary = _read(replay.ROOT/'summary.json')
    raw = replay.ROOT/'replies.json.gz'
    plan = replay.ROOT/'protocol.json'
    assert summary['protocol'] == _hash(plan) and summary['replies'] == _hash(raw)
    rows = _read(raw)
    assert [[r['source'], r['point_index']] for r in rows] == _read(plan)['cases']
    for k, result in replay.summary(rows).items():
        assert summary[k] == result
    assert summary['switch']['answers'] == len(rows)
    assert summary['actual_support'].get('missing', 0) == 0


@pytest.mark.parametrize('label', list(evidence.PANELS))
def test_observed_patch_receipts(label):
    name, partner = evidence.PANELS[label]
    rows = evidence.collect(evidence.ROOT.parent/name, partner)
    result = _read(evidence.ROOT/f'{label}.json')
    raw = evidence.ROOT/f'{label}.json.gz'
    assert result['raw'] == _hash(raw)
    assert result['offers'] == len(rows)
    for observed, expected in zip(evidence.audit(rows), _read(raw), strict=True):
        assert observed['error_m'] < 1e-8
        for key in ('game', 'point', 'leg', 'reach', 'selection', 'touch', 'legal'):
            assert observed[key] == expected[key]
        if observed['proof']:
            np.testing.assert_allclose(observed['proof']['state'], expected['proof']['state'],
                                       atol=1e-8, rtol=0.)
        if not observed['touch']:
            assert observed['proof'] is not None


def test_unanswered_edge_ball_is_retained():
    name, _ = evidence.PANELS['early']
    folder = evidence.ROOT.parent/name
    source = _read(folder/'prior.json')
    losses = [p for i in range(len(source['files']))
              for p in _read(folder/f'prior-{i:02}.json.gz')['points']
              if p['reason'] == 'opponent_miss']
    assert len(losses) == 1
    point = losses[0]
    defense = point['placements']['requested'][-1]['defense']
    assert not defense['accepted'] and defense['possible_norm_and_translation'] == 0
    assert point['closing_count'] == point['opening_count'] + len(point['counted_times'])
    assert source['coverage']['legal'] == source['coverage']['answered'] + 1
