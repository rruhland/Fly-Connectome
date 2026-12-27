"""CL1777. Signed effort labels, repeated public decisions and native evidence."""
import json

import numpy as np
import pytest

from scripts.continual import rally_reuse as policy
from scripts.continual import rally_reuse_screen as screen, rally_reuse_score as score
from scripts.continual import rally_reuse_credit as credit, rally_reuse_plot as chart
from scripts.continual import rally_reuse_complete as series, rally_reuse_replay as replay
from scripts.continual import rally_reuse_finish as finish
from scripts.continual import rally_reuse_retention as retention


@pytest.fixture(scope='module')
def trials():
    return series.load()[0]


@pytest.fixture(scope='module')
def report():
    return json.loads(score.REPORT.read_bytes())


def test_lateral_demand_depends_on_waiting_clock_and_velocity():
    keys = np.zeros((32, 6))
    code = np.zeros(11)
    code[[0, 4, 5, 9, 10]] = [-.4, .65, .02, -.01, 1.5]
    f = np.array([0., 0., .4, 0., 0., 0.])
    answer = policy.waiting((keys, np.tile(code, (32, 1))), f)
    np.testing.assert_allclose(answer, np.array([-.48, .69])/21)


def test_update_reset_fixed_and_rotation_read_only_the_past():
    rng = np.random.default_rng(1777)
    pairs = [(rng.normal(size=6), rng.normal(size=2)) for _ in range(20)]
    models = {k: policy.Timing(pairs, k) for k in policy.ROLES}
    x = rng.normal(size=6)
    guess = models['update'].choose(x)
    np.testing.assert_array_equal(models['fixed'].choose(x), guess)
    assert not np.array_equal(guess, models['rotate'].choose(x))
    assert not models['cold'].choose(x).any()
    label = np.array([5., 8.])
    for m in models.values():
        m.observe(x, label)
        m.start()
    label[:] = 1000
    assert len(pairs) == 20 and len(models['update'].pairs) == 21
    np.testing.assert_array_equal(models['update'].pairs[-1][1], [5., 8.])
    assert not np.array_equal(guess, models['update'].choose(x))
    for name in ('fixed', 'reset'):
        np.testing.assert_array_equal(models[name].choose(x), guess)


def test_disjoint_screen_and_labels():
    data = json.loads(screen.SCREEN.read_bytes())
    assert data['advance'] and len(data['rows']) == 228
    practice = screen.read(screen.PRACTICE)['games']
    assert len(policy.practice(practice, screen.bank())) == 159
    assert {g['points'][0]['card']['id'] for g in practice}.isdisjoint(r['id'] for r in data['rows'])
    for name in (*policy.ROLES, 'original', 'always'):
        result = screen.summary(data['rows'], name)
        assert result == data['reports']['all'][name]
    assert data['reports']['all']['update']['legal'] == dict(total=183, gained=3, lost=0)
    assert data['reports']['all']['update']['stable'] == dict(total=169, gained=3, lost=0)
    assert data['reports']['all']['update']['switches'] == 10


def test_physical_prefix_is_required():
    def game(first, choice):
        point = dict(card=1, shot=1, obs=[[True, first], [True, None]], actions=[[0.], [choice]],
                     placements=dict(delivered=[{}, dict(far_contact=1, near_bounce=2, near_landed=bool(choice))]))
        return dict(points=[point], returns=int(choice))
    assert score.compare(game(1, 1), game(1, 0))['direct'] == 1
    with pytest.raises(AssertionError):
        score.compare(game(2, 1), game(1, 0))


def test_pinned_inputs(trials, report):
    inputs = [trials, report, json.loads(screen.SCREEN.read_bytes()),
              json.loads(credit.OUT.read_bytes()), json.loads(replay.OUTPUT.read_bytes()),
              json.loads(finish.OUT.read_bytes()), json.loads(retention.OUT.read_bytes())]
    hashes = {}
    for data in inputs:
        for p, h in data['pins'].items():
            assert h == hashes.setdefault(p, h)
    assert all(screen.digest(p) == h for p, h in hashes.items())
    assert all(screen.digest(p) == h for p, h in screen.LOCKS.items())


def test_complete_starts_and_recorded_associations(trials, report):
    games, records = score.integrate(trials)
    full = report['comparisons']['all']
    selected = [k for k, g in games.items() if set(score.BASE) <= set(g)]
    assert full['n'] == len(selected)
    assert full == score.report(games, records, selected, score.BASE)
    for g in games.values():
        for run in g.values():
            result = score.judge(run)
            assert result['offers'] == run['returns']+1
    assert (policy.ROOT/'rallies.svg').read_text() == chart.figure(report)


def test_replay_coverage_and_proofs(trials):
    data = json.loads(replay.OUTPUT.read_bytes())
    assert set(data['schedule']) == set(trials['branches'])
    assert list(data['proofs']) == data['schedule'][:len(data['proofs'])]
    assert data['commands']['original'] > 0 and data['commands']['fixed'] > 0
    if len(data['proofs']) < len(data['schedule']):
        assert data['blocked'] == data['schedule'][len(data['proofs'])]
    for key, rows in data['proofs'].items():
        g = trials['branches'][key]
        assert rows[-1]['count']['closing'] == g['returns']
        for proof, p in zip(rows, g['points'], strict=True):
            assert proof['steps'] == len(p['actions']) and proof['count']['closing'] == p['closing_count']


def test_credit_deletions_preserve_matched_first_decision(report):
    data = json.loads(credit.OUT.read_bytes())
    main = report['comparisons']['all']
    assert len(data['first']) == main['contrasts']['fixed']['changed']
    for e in data['first']:
        assert e['use']['fixed'] != e['use']['update']
        assert e['tick'] == e['compare']['first']
        assert all(tuple(pair) != (e['panel'], e['i']) for pair in e['omit']['switches'])
        assert e['omit']['tried'] >= len(e['omit']['switches'])


def test_common_prefix_reproduces_preparation(trials):
    """At the first deviation from stock, match the isolated cut and onset."""
    screen_data = json.loads(screen.SCREEN.read_bytes())
    raw = screen.read(screen.TEST)['rows']
    indexed = {}
    for case, result in zip(raw, screen_data['rows'], strict=True):
        key = case['panel'], case['id'], case['leg']
        assert key == (result['panel'], result['id'], result['leg']) and key not in indexed
        indexed[key] = case, result
    originals = {k: screen.read(p)['games'] for k, p in screen.HISTORY.items()}
    roles = ('update', 'fixed', 'reset')
    prior = policy.practice(screen.read(screen.PRACTICE)['games'], screen.bank())
    timing = {role: policy.Timing(prior, role) for role in roles}
    changed = dict.fromkeys(roles, 0)
    for row in trials['rows']:
        panel, i, role = row['panel'], row['i'], row['role']
        learner = timing[role]
        learner.start()
        original = originals[panel][i]
        active = original if row['source'] == 'stock' else trials['branches'][row['source']]
        first = row['first']
        assert active['requests'][0]['tick'] == original['requests'][0]['tick']
        assert active['requests'][0]['choice'] == original['requests'][0]['choice']
        point, = active['points']
        uid = point['card']['id']
        if first is not None:
            changed[role] += 1
        for j, e in enumerate(row['lessons'], 1):
            tick = active['requests'][j]['tick']-e['lead']
            if first is None or tick <= first:
                cut, isolated = indexed[panel, uid, j]
                assert cut['x'] == e['packet'] and cut['lead'] == e['lead']
                assert cut['ref'] == point['obs'][tick][3]
                guess = learner.choose(cut['x'])
                assert learner.early(guess) == e['early'] == (first == tick)
                if role in ('fixed', 'reset'):
                    np.testing.assert_array_equal(guess, isolated['prediction'][role])
                commands = point['actions'][tick:tick+e['lead']]
                rates = cut['rates'][2 if e['early'] else 0][:e['lead']]
                np.testing.assert_array_equal(np.array(commands)[:, :5], rates)
            learner.observe(e['packet'], np.asarray(e['target']))
    assert changed['update'] == 27 and changed['fixed'] == changed['reset']


def test_whole_game_controls(report):
    main = report['comparisons']['reset']
    assert main['n'] == 48
    expected = {'original': (228, 3), 'update': (271, 4), 'fixed': (260, 4), 'reset': (260, 4)}
    for role, result in main['results'].items():
        assert (result['total'], result['median']) == expected[role]
        assert result['partner'] == result['fallback'] == result['zero'] == 0
    for row in main['rows']:
        assert row['vs']['reset'] == row['vs']['fixed']
    assert main['contrasts']['fixed']['trimmed'] == 7
    assert report['comparisons']['1102']['contrasts']['original']['trimmed'] == -11


def test_independent_court_witnesses_every_changed_game(trials):
    first = json.loads(replay.OUTPUT.read_bytes())
    more = json.loads(finish.OUT.read_bytes())
    assert more['queue'] == finish.remaining(trials, first)
    assert not more['remaining'] and list(more['proofs']) == more['queue']
    proofs = {**first['proofs'], **more['proofs']}
    assert list(proofs) == first['schedule'] and len(proofs) == 33
    assert sum(p['steps'] for rows in proofs.values() for p in rows) == 31856
    assert sum(first['commands'].values()) == 127871
    for key, rows in proofs.items():
        g = trials['branches'][key]
        assert rows[-1]['count']['closing'] == g['returns']
        for proof, p in zip(rows, g['points'], strict=True):
            assert proof['steps'] == len(p['actions']) and proof['count']['closing'] == p['closing_count']


def test_timing_credit_precedes_only_later_gains():
    data = json.loads(credit.OUT.read_bytes())
    first = data['first']
    assert all(row['use']['update'] == row['use']['previous'] != row['use']['reset'] for row in first)
    assert all(row['compare']['matched'] and not row['compare']['direct'] for row in first)
    gains = [row for row in first if row['compare']['delta'] > 0]
    assert len(gains) == 5
    assert sum(row['compare']['delta'] for row in gains if
               row['use']['update'] != (row['truth'] > data['limit'])) == 6
    assert sum(row['use']['update'] == row['use']['shifted'] for row in gains) == 3


def test_history_substitutions_are_reproducible(trials):
    data = json.loads(retention.OUT.read_bytes())
    data.pop('pins')
    assert retention.check(trials) == data
    observed = data['results']
    assert observed['previous']['changed'] == [[6110, 14]]
    assert observed['frozen_games']['changed'] == [[4800, 4]]
    assert observed['original_games']['changed'] == [[3742, 2], [6110, 14]]
    for name in ('previous', 'frozen_games', 'original_games'):
        assert observed[name]['kept'] == observed['update']['kept']
    assert observed['reset']['kept'] == []
    assert [row['kept'] for row in data['first'] if row['delta']] == [31, 1, 30, 0, 0]


def test_initial_budget_prefix_retained(trials):
    games, records = score.integrate(trials)
    subset = list(games)[:40]
    assert trials['cutoff'][:3] == [1102, 16, 'update']
    first = score.report(games, records, subset, score.BASE)
    assert [first['results'][k]['total'] for k in score.BASE] == [182, 223, 214]
    assert first['contrasts']['original']['trimmed'] == 15
    assert first['contrasts']['fixed']['trimmed'] == 5
    speeds = {k: first['results'][k]['motion']['measured']['rapid_rate'] for k in score.BASE}
    assert speeds['fixed'] < speeds['update'] < speeds['original']
