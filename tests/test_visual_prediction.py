import json
from copy import deepcopy


from scripts.continual import visual_prediction as learn, visual_prediction_score as score

PRIOR = dict(center=[0., 0.], scale=[1., 1.], coef=[.1, 0., 0.])


def test_geometric_cancellation():
    assert [learn.action(y) for y in (-.2, -.08, 0., .08, .2)] == [1, 0, 0, 0, 2]


def test_missing_observation_keeps_previous_choice():
    for role in learn.ROLES:
        m = learn.Memory(PRIOR, role)
        state = m.state()
        m.update(None, .13)
        m.update([0., 0.], None)
        assert m.predict(None) is None and m.state() == state


def test_first_mistake_changes_next_estimate_and_survives_restore():
    z = [0., 0.]
    for role, expected in [('online', 0.), ('cold', -.2/3), ('locked', .1), ('last', None)]:
        m = learn.Memory(PRIOR, role)
        assert m.predict(z) == {'online': .1, 'cold': 0., 'locked': .1, 'last': None}[role]
        m.update(z, -.2)
        restored = learn.Memory(PRIOR, role)
        restored.restore(m.state())
        assert restored.predict(z) == expected


def test_physical_proof_cannot_skip_score_or_motion_changes():
    g = dict(returns=2, points=[dict(times=[0], actions=[1], events=[2], obs=[3])])
    h = deepcopy(g)
    h['points'][0]['times'] = [5]
    assert score.replay.same_physics(g, h)
    for k in ('actions', 'events', 'obs'):
        bad = deepcopy(h)
        bad['points'][0][k] = [42]
        assert not score.replay.same_physics(g, bad)
    assert not score.replay.same_physics(g, dict(h, returns=3))


def test_forecasts_and_decisions_reconstruct_from_earlier_games():
    d = json.loads((score.ROOT/'results.json').read_text())
    prior = json.loads(score.study.PRIOR.read_text())['fitted']
    for i, role in enumerate(learn.ROLES):
        games = [g for b in range(8) for g in score.job.worker._read(score.study.path(i, b))['games']]
        assert len(games) == 24
        assert score.batch_check(prior, role, games) == d['rows'][role]
    assert score.analyze(d['rows']) == (d['panels'], d['checks'])
    assert d['checks'] == dict(impact=True, restored=True, locked=True, cold=False)
    assert d['stats']['cold']['misses'] == 1
    assert d['panels']['all']['totals']['cold']['returns'] == d['stats']['cold']['replies'] + 1
