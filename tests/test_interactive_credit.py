"""CL1493. No simulator required for the public reissue and credit checks."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import interactive_credit as score
from scripts.continual import interactive_credit_practice as practice
from scripts.continual import interactive_credit_trials as trials


def read(name):
    return json.loads((score.ROOT/name).read_text())


@pytest.mark.parametrize('rule, expected', [
    ('update', 'oooaa'), ('wins', 'ooooo'), ('faults', 'ooaoo'),
    ('reversed', 'oaaaa'), ('original', 'ooooo'), ('alternative', 'aaaaa')])
def test_credit_action_precedes_result(rule, expected):
    player = score.Credit(rule)
    actions = []
    for award in (True, False, False, True, False):
        actions.append(player.choose()[0])
        player.observe(award)
    assert ''.join(actions) == expected


def test_no_labels_and_bounded_evidence():
    player = score.Credit()
    with pytest.raises(ValueError):
        player.observe('medium')
    with pytest.raises(ValueError):
        score.Credit('privileged')
    for _ in range(10):
        player.observe(True)
    for _ in range(2):
        player.observe(False)
    assert player.choose() == 'original'
    player.observe(False)
    assert player.choose() == 'alternative'


def test_original_coefficient_reproduces_practice_cost():
    # A linear test body with nonzero translation and changing face normal.
    class Body:
        @staticmethod
        def pose(q):
            return np.column_stack([q[:, :3], np.sin(q[:, 3]), np.cos(q[:, 3]), q[:, 4]])
    z = np.random.default_rng(1493).uniform(-1, 1, (12, 12))
    args = (z, Body(), np.zeros(3), np.zeros(5), np.full(5, .04),
            np.array([.1, .91, .4, .1, -3., -1.]), np.tile([[.1], [-1.], [1.]], (1, 5)))
    base = practice.fit.residual(*args)
    np.testing.assert_allclose(practice.residual(*args, ratio=1.89), base, atol=1e-12)
    other = practice.residual(*args)
    assert np.any(base[:, 4:7] != other[:, 4:7])
    np.testing.assert_array_equal(base[:, :4], other[:, :4])
    np.testing.assert_array_equal(base[:, 7:], other[:, 7:])


def test_all_command_hashes_from_public_records():
    doc = read('branches.json')
    assert not doc['missing'] and doc['delay'] == 2 and len(doc['rows']) == 93
    root = Path('artifacts')
    with gzip.open(root/'cl486_live_revision/online/live-0.json.gz') as f:
        games = json.load(f)['games']
    with np.load(root/'cl242_recall_games/motor.npz') as data:
        limits = data['limits'][:, :5]
    np.testing.assert_array_equal(limits, doc['limits'])
    bank = []
    for slot in range(4):
        with np.load(root/f'cl908_intercept_memory/train-{slot}.npz') as d:
            bank.append((d['keys'], d['coordinates']))
    keys, original = map(np.vstack, zip(*bank, strict=True))
    with np.load(practice.COORDS) as src:
        alternative = src['coordinates']
    assert alternative.shape == original.shape == (2216, 11)
    old = json.loads((trials.wide.ROOT/'results.json').read_text())
    for row, base in zip(doc['rows'], old['rows']['2'], strict=True):
        game = games[row['game']]
        point, = game['points']
        assert point['card']['id'] == base['id'] == row['id']
        req = game['requests'][row['leg']]
        assert base['leg'] == row['leg']
        key = np.asarray(req['choice']['f'])
        ref = np.asarray(point['obs'][req['tick']][3][:5])
        np.testing.assert_array_equal(key, row['key'])
        np.testing.assert_array_equal(ref, row['ref'])
        motion = trials.movements(key, ref, limits, keys, (original, alternative))
        assert row['first_applied'] == 2 and np.any(motion[0][0][0] != motion[1][0][0])
        for i, (rates, fallback) in enumerate(motion):
            assert fallback == row['fallback'][i] is None
            assert np.max(abs(rates)) <= .8 and rates.shape == (46, 5)
            for m in score.MATERIALS:
                role = row[m]['arms'][score.ACTIONS[i]]
                assert role['sent'] == sha256(rates[:role['steps']].tobytes()).hexdigest()
                assert len(role['wins']) == 3 and role['wins'][0] == role['legal']
                common = row[m]['common']
                assert score.prior.movement(rates[:common-1]*limits[0]) == role['issued']
        assert all(row['stock']['arms']['original'][k] == base['arms']['six'][k]
                   for k in ('sent', 'wins', 'contact', 'steps'))


def test_counterfactuals_are_invisible_and_changes_are_hidden():
    rows = read('branches.json')['rows']
    trace = score.run_order(rows, 0)
    for row, turn in zip(rows, trace, strict=True):
        m = 'medium' if 6 <= row['game'] < 18 else 'stock'
        selected = turn['choices']['update'][0]
        for name, arm in row[m]['arms'].items():
            if name != selected:
                arm['legal'] = not arm['legal']
    after = score.run_order(rows, 0)
    assert [r['choices']['update'] for r in after] == [r['choices']['update'] for r in trace]
    # Neither hidden change can reset the memory or give the new material.
    boundary = [t['choices']['update'] for t in trace if t['game'] in (6, 18) and not t['leg']]
    assert boundary == [['original', 1], ['alternative', 0]]
    assert all(t['choices']['reset'] == ['original', 0] for t in trace if t['leg'] == 0)


def test_repeated_legs_and_paired_orders_are_grouped():
    rows = read('branches.json')['rows']
    with pytest.raises(ValueError):
        score.summarize(rows[:1]+rows)
    with pytest.raises(ValueError):
        score.summarize(rows[::-1])
    turns = [t for k in range(2) for t in score.run_order(rows, k)]
    assert len(turns) == 186
    against = score.totals(turns)['update']['against']
    for role, paired in against.items():
        gains = {}
        for t in turns:
            a, b = (t['arms'][name]['legal'] for name in ('update', role))
            gains[t['id']] = gains.get(t['id'], 0)+int(a)-int(b)
        assert paired['trimmed'] == sum(gains.values()) - max(0, max(gains.values()))


def test_saved_decision_and_robust_cases():
    records = [read(name) for name in ('practice.json', 'branches.json', 'results.json')]
    assert all(score.prior.digest(path) == digest for d in records for path, digest in d['pins'].items())
    stats = score.summarize(records[1]['rows'])
    assert stats == {k:v for k,v in records[2].items() if k not in ('cpu', 'pins')}
    assert stats['decision'] == 'stop' and stats['gates']['complete']
    stock = stats['opportunity']['stock']['original']
    medium = stats['opportunity']['medium']['alternative']
    assert stock['robust'] == [[12352, 3]] and stock['robust'][0] in medium['robust']
    assert medium['robust_launches'] == [1, 2]
    assert not any(r['leg'] == 0 and all(r['medium']['arms']['alternative']['wins'])
                   for r in records[1]['rows'])
    assert [stats['full']['pooled'][r]['legal'] for r in score.ROLES] == [82, 70, 85, 66, 70, 80, 81]
