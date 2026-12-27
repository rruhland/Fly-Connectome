"""Matched scalar-dose experiments have separate public histories and identical motors."""
import json

import numpy as np
import pytest

from scripts.continual import rally_carry as policy
from scripts.continual import rally_carry_score as score
from scripts.continual import rally_carry_resolution as grid
from scripts.continual import rally_carry_witness as witness


@pytest.fixture()
def prior():
    a, b = policy.feedback.Gain(), policy.feedback.Gain()
    a.cross, a.norm, a.last = 5., 7., .72
    b.cross, b.norm, b.last = 2., 11., .19
    return {'saved': a, 'lost': b}


def test_roster():
    seq = list(policy.schedule())
    assert len(seq) == len(set(seq)) == 80
    assert [t[0] for t in seq[::5]] == [624, 651]*8
    assert seq[-1] == (651, 7, 'cold')


def test_only_prior_estimate_changes(prior):
    first = policy.initial(prior, 'carry')
    miss = policy.initial(prior, 'miss')
    assert first.norm == miss.norm and first.last == miss.last
    assert miss.read() == prior['lost'].read()
    assert policy.initial(prior, 'cold').norm == 1.
    with pytest.raises(ValueError):
        policy.initial(prior, 'unknown')


def test_restoring_histories(prior):
    carry = policy.initial(prior, 'carry')
    carry.cross += 4.
    assert policy.start(prior, carry, 'carry').cross == 9.
    assert policy.start(prior, carry, 'reset').cross == 5.
    assert prior['saved'].cross == 5.


def test_missing_does_not_teach(prior):
    gain = policy.initial(prior, 'carry')
    req = dict(revision={'gain': gain.read()})
    assert not policy.update(gain, req)
    assert policy.snapshot(gain) == policy.snapshot(prior['saved'])


def test_updates_only_after_received_measurement(prior):
    gain = policy.initial(prior, 'carry')
    delta = np.array([.03, 0., 0., 0., 0., 0.])
    req = dict(choice={'f': np.zeros(6)},
               revision=dict(gain=gain.read(), delta=delta, weight=.5, later=delta, learned_at=8))
    assert policy.update(gain, req)
    assert gain.norm == 7.25 and gain.cross == 5.5
    with pytest.raises(AssertionError):
        policy.update(gain, req)


def test_forecast_order_and_reset(prior):
    delta = np.array([.03, 0., 0., 0., 0., 0.])
    def request(g):
        return dict(choice={'f': np.zeros(6)},
                    revision=dict(length=4, gain=g, delta=delta, weight=1., later=delta, learned_at=6))
    games = {(624, 0): {'carry': dict(requests=[request(5/7), request(6/8)])},
             (624, 1): {'carry': dict(requests=[request(7/9)])},
             (651, 0): {'carry': dict(requests=[request(5/7)])}}
    rows = score.forecast(games, prior)
    assert rows[0]['estimates']['cold'] == 0.
    assert rows[1]['estimates']['cold'] == .5
    assert rows[2]['estimates']['reset'] == rows[2]['estimates']['fixed'] == 5/7
    assert rows[3]['estimates']['cold'] == 0.


def test_early_forecasts_weight_games_not_duration():
    row = {k: 0. for k in grid.ALL}
    rows = [dict(i=0, panel=1, errors=row, can=False)]*5
    rows += [dict(i=0, panel=1, errors={k: 99. for k in row}, can=True),
             dict(i=1, panel=1, errors={k: 2. for k in row}, can=False)]
    out = score.accuracy(rows)
    assert out['all']['detail']['carry']['early'] == 1.
    assert out['actionable']['detail']['carry']['first'] == 99.


def test_empty_history():
    assert score.accuracy([]) == {'all': None, 'actionable': None}


def test_cue_filter_and_offset():
    def request(t, n, w):
        return dict(tick=t, revision=dict(length=n, weight=w, delta=[1.]))
    game = dict(points=[dict(offers=1, obs=[None]*7), dict(offers=3, obs=[None]*20)])
    r = dict(requests=[request(3, 5, 1.), request(9, 4, 1.), request(14, 9, 1.), request(19, 3, 0.)])
    assert list(witness.cues(r, game)) == [(1, 2, 1, 0), (1, 7, 2, 1)]


@pytest.fixture()
def limits():
    return np.array([[.05]*5, [-.7]*5, [.7]*5])


def test_no_effect_with_missing_change(limits):
    base = np.ones((46, 5))*.05
    out = grid.correct(None, np.ones(6), np.zeros(5), limits, base, np.zeros(6), 1.)
    np.testing.assert_array_equal(base, out)
    assert not np.shares_memory(base, out)


def test_grid_preserves_prefix_and_limits(monkeypatch, limits):
    def direct(bank, f, origin, bounds):
        return np.full((46, 5), f[0])
    monkeypatch.setattr(grid.motor, 'read', direct)
    req = dict(choice={'f': [.02]*6}, revision=dict(delta=[.01]*6, length=4, weight=1.))
    estimates = dict.fromkeys(grid.ALL, .94)
    estimates.update(none=0., unit=1.)
    idx, actions = grid.proposal(None, limits, np.zeros(5), req, estimates)
    assert idx['carry'] == idx['fixed'] == 0
    for a in actions:
        np.testing.assert_array_equal(a[:4], np.full((4, 5), .02))
    dest = grid.targets(np.zeros(5), actions[idx['grid_carry']], limits)[5:]/grid.encoder.PERIOD
    np.testing.assert_allclose(dest, np.rint(dest), rtol=0., atol=1.e-11)
    assert np.max(abs(actions)) <= .8


def test_cumulative_limits(limits):
    path = grid.targets(np.zeros(5), np.full((46, 5), .8), limits)
    np.testing.assert_allclose(path[-1], .7)


def test_signed_pairing():
    q = np.zeros((2, 6, 5)).tolist()
    rows = [dict(index={'actor': 1, 'other': 0}, wins=[[0, 1]]*9, key=key, steps=[6, 6],
                 leg=leg, measured=6, references=q, q=q) for key, leg in [('a', 1), ('a', 2), ('b', 1)]]
    out = grid.compare(rows, 'actor', 'other')
    assert out['net'] == 3 and out['omit'] == 1
    assert out['different'] == 3 and out['moved'] == 0


def test_evidence_links():
    lock = json.loads(score.LOCK.read_bytes())
    data = policy.read(score.OUT)
    assert data['lock'] == policy.digest(score.LOCK)
    assert lock['rows'] == [list(t) for t in policy.schedule()]
    assert all(policy.digest(policy.ROOT/f'{k}.json.gz') == v for k, v in data['branches'].items())


def test_donor_reconstruction():
    history = policy.donors()
    assert abs(history['saved'].read()-.9402509290325703) < 1.e-12
    assert abs(history['lost'].read()-.9355661510765658) < 1.e-12


def test_paid_returns_and_reissued_outcomes():
    result = json.loads(score.RESULT.read_bytes())
    data = policy.read(score.OUT)
    complete = data['rows'][:result['n']*len(policy.ROLES)]
    for role in policy.ROLES:
        seq = [policy.read(policy.ROOT/(r['key']+'.json.gz'))['returns'] for r in complete if r['role'] == role]
        assert seq == result['combined']['scores'][role]['scores']


def test_witness_coverage():
    proof = json.loads(witness.REPORT.read_bytes())
    assert list(proof['games']) == proof['order'][:len(proof['games'])]
    with np.load(witness.CUTS) as cuts:
        assert all(len(a) == len(proof['metadata']) for a in cuts.values())


def test_resolution_reconstruction():
    result = json.loads(grid.RESULT.read_bytes())
    data = policy.read(grid.TRIALS)
    rows = data['rows']
    for r in rows:
        assert len(r['wins']) == (9 if len(set(r['wins'][0])) > 1 else 3)
        assert not np.any(np.asarray(r['wins']) & ~np.asarray(r['hits']))
        assert all(t[:4] == r['tapes'][0][:4] for t in r['tapes'])
    for name, subset in [('short', rows[:data['n'][0]]), ('long', rows[data['n'][0]:])]:
        assert grid.summary(subset) == result['panels'][name]['all']


def test_reproduce_figure():
    from xml.etree import ElementTree
    from scripts.continual import rally_carry_figure as chart
    result = json.loads(score.RESULT.read_bytes())
    svg = chart.render(result)
    ElementTree.fromstring(svg)
    assert chart.FIGURE.read_text() == svg


def test_independent_witness_counts():
    proof = json.loads(witness.REPORT.read_bytes())
    for key, items in proof['games'].items():
        g = policy.read(policy.ROOT/f'{key}.json.gz')
        assert sum(r['steps'] for r in items) == sum(len(p['obs']) for p in g['points'])
        assert items[-1]['count']['closing'] == g['returns']


def test_coverage_protects_candidate_priority():
    summary = {'combined': {'vs': {'fixed': {'rows': [
        {'change': {'direct': 1}, 'keys': ['a', 'c']}]}}}}
    games = {k: {'returns': n} for k, n in zip('abcd', [10, 20, 3, 15])}
    rows = [{'key': 'a', 'role': 'carry'}]
    assert witness.order(summary, rows, games) == ['a', 'b', 'c', 'd']
