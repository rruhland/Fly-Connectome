import json

import numpy as np

from scripts.continual import free_intercept as fit, free_intercept_score as check
from scripts.continual import intercept_memory as motor, intercept_memory_score as direct
from scripts.continual import intercept_games as games, intercept_games_score as report


def test_ramp_and_integrated_code_reproduce_teacher():
    np.testing.assert_allclose(fit.ramp(np.arange(-1., 6.), 4.), [0., 0., .125, .5, 1.125, 2., 3.])
    cap = np.array([.044, .026, .021, .05, .045])
    initial = np.array([0., -1.7, -1.69, 1.58, -.72])
    limits = np.array([[.087]*5, [-1.7]*5, [1.7]*5])
    z = np.random.default_rng(71).uniform(-1., 1., (10, 12))
    t, q, _, v = fit.endpoints(z, initial, cap, 32.5)
    actual = fit.rates(z, initial, cap, 32.5, limits)
    for j in range(len(z)):
        code = np.r_[q[j]-initial, v[j], t[j, 0]-32.5]
        np.testing.assert_allclose(motor.decode(code, 32.5, initial, limits), actual[j], atol=1.e-13)
        path = initial+np.cumsum(actual[j]*limits[0], axis=0)
        assert (path >= limits[1]-1.e-12).all() and (path <= limits[2]+1.e-12).all()
    assert np.max(abs(actual)) < .8


def test_travel_never_crosses_restarts():
    def point(offset):
        return dict(obs=[[False, None, [offset+i*.02]*5] for i in range(12)])
    games = [dict(points=[point(5), point(-5)], requests=[dict(tick=t, clock=12) for t in (0, 12)])]
    np.testing.assert_allclose(fit.speeds(games), [.02]*5)


def test_memory_read_has_no_solver_dependency(monkeypatch):
    def forbidden(*args):
        raise AssertionError('planning called during direct movement')
    bank, ids, _ = direct.trial.training(set())
    assert len(bank[0]) == 2216 and ids
    monkeypatch.setattr(fit, 'solve', forbidden)
    for role in motor.ROLES:
        u = motor.read(bank, bank[0][22], np.zeros(5), np.array([[.087]*5, [-1.7]*5, [1.7]*5]), role)
        assert u.shape == (46, 5) and abs(u).max() <= .8


def test_held_native_results_include_all_arrivals_and_heights():
    for module in (check, direct):
        root = module.ROOT
        data = [r for i in range(4) for r in module.worker._read(root/f'case-{i}.json.gz')['rows']]
        d = json.loads((root/'results.json').read_text())
        assert len({(v['id'], v['leg']) for v in data}) == 93
        result = module.screen(data)
        assert result['summary'] == d['summary']
        assert d['passed'] and result['passed']
        for k in result['summary']:
            assert all(len(r[k]['wins']) == len(r[k]['contacts']) == 5 for r in data)


def test_unseen_launch_ids():
    _, excluded, _ = direct.trial.training(set())
    deck = direct.trial.load(games.DECK, set())['deck']
    assert len(deck['assessment']) == 24
    assert excluded.isdisjoint(map(int, deck['fingerprints']))


def test_one_long_game_cannot_earn_credit():
    def stats(scores):
        return dict(scores=scores, median=float(np.median(scores)), zeros=scores.count(0))
    sample = dict(rolling=stats([2]*24), initial=stats([3]*24), unit=stats([3]*24),
                  carry=stats([3]*23+[20]))
    assert report.compare(sample)['acquired']
    assert not report.compare(sample)['credit']
    sample['carry'] = stats([4]*24)
    assert report.compare(sample)['credit']
    sample['carry'] = stats([0]+[5]*23)
    assert not report.compare(sample)['credit']


def test_panel_replay_and_gain_audit():
    d = direct.trial.load(games.ROOT/'results.json', set())
    for i, k in enumerate(games.ROLES):
        batch, _ = report.review.verify(games.ROOT, k, i, set())
        assert len(batch) == 24
        assert d['stats'][k]['scores'] == [g['returns'] for g in batch]
        assert d['stats'][k]['motion'] == report.motion(batch)
        if k != 'initial':
            assert report.review.feedback(batch, k) == d['offers'][k]
    assert report.compare(d['stats']) == d['comparison']


def test_empty_game_state_keeps_all_reused_trajectories():
    from scripts.continual import intercept_reset_score as empty
    d = direct.trial.load(empty.ROOT/'results.json', set())
    carried = direct.trial.load(games.ROOT/'results.json', set())['stats']['carry']
    assert empty.compare(carried, d['stats']) == d['comparison']
    assert len(d['fresh']) == 12
    assert all(i in d['fresh'] or v == 0 for i, v in enumerate(d['comparison']['deltas']))
