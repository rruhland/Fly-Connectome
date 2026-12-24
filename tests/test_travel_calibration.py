import numpy as np

from scripts.continual import travel_calibration as trial, travel_calibration_score as score


def test_public_deficit_is_perfect_when_requested_motion_observed():
    u = np.ones((12, 5))*.3
    stride = np.ones(5)*.07
    q = np.vstack((np.zeros(5), np.cumsum(u*stride, axis=0)))
    np.testing.assert_array_equal(trial.feature(q, u, stride), np.zeros(3))
    assert (trial.feature(.5*q, u, stride) > .45).all()


def test_first_shift_is_invisible_and_reset_discards_evidence():
    mu = np.array([[[0.], [0.]], [[1.], [1.]]])
    rows = [dict(game=g, leg=j, id=g, x=mu, wins=[[[True, True]]*2]*2)
            for g in range(8, 24) for j in range(2)]
    carry = score.play(rows, mu, False, 'carry')
    reset = score.play(rows, mu, False, 'reset')
    assert [s['choice'] for s in carry[8:11]] == [0, 1, 1]
    assert [s['choice'] for s in reset[8:11]] == [0, 1, 0]
    assert [s['choice'] for s in carry[16:18]] == [1, 0]
    assert [s['choice'] for s in reset[16:18]] == [0, 0]
    # A counterfactual output at the current offer cannot affect its decision.
    rows[8]['x'] = mu[::-1]
    changed = score.play(rows, mu, False, 'carry')
    assert changed[8]['choice'] == carry[8]['choice']
    assert changed[9]['choice'] != carry[9]['choice']


def test_case_inputs_rebuild_counterbalanced_schedule():
    result = trial.load(trial.ROOT/'results.json', set())
    data = [r for i in range(4) for r in trial.load(trial.ROOT/f'case-{i}.json.gz', set())['rows']]
    d = score.evaluate(sorted(data, key=lambda r: (r['game'], r['leg'])))
    assert d['stats'] == result['stats'] and d['logs'] == result['logs']
    assert all(s['opening']['n'] == 32 and s['switch']['n'] == 6 for s in d['stats'].values())


def test_first_two_readings_are_sufficient_to_reproduce_choice():
    from scripts.continual import onset_model as model, onset_revision as job
    weights = np.array(trial.load(model.ROOT/'results.json', set())['runs']['count']['weights'])
    for r in trial.load(trial.ROOT/'case-0.json.gz', set())['rows']:
        q, u = np.array(r['q'][0][0]), np.array(r['u'][0])
        expected = job.select(weights, u, q, r['stride'])
        q[3:] = np.nan
        u[1:] = np.nan
        assert job.select(weights, u, q, r['stride']) == expected


def test_revision_keeps_the_prefix_and_recovers_integral_without_clipping():
    from scripts.continual import onset_revision as job
    a, b = np.zeros((46, 5)), np.full((46, 5), .1)
    u = job.blend(a, b)
    np.testing.assert_array_equal(u[:2], a[:2])
    np.testing.assert_array_equal(u[8:], b[8:])
    np.testing.assert_allclose(u[:8].sum(0), b[:8].sum(0))
    assert np.max(abs(job.blend(a, 8*b))) <= .8


def test_load_recognition_and_motion_scores_reproduce():
    from scripts.continual import onset_model as model, onset_revision_score as judge
    cases = [r for i in range(4) for r in trial.load(trial.ROOT/f'case-{i}.json.gz', set())['rows']]
    cases.sort(key=lambda r: (r['game'], r['leg']))
    d = trial.load(model.ROOT/'results.json', set())
    for label in ('native', 'count'):
        result = model.evaluate(cases, label == 'count')
        assert result['stats'] == d['runs'][label]['stats']
    inputs = [r for i in range(4) for r in trial.load(judge.ROOT/f'case-{i}.json.gz', set())['rows']]
    assert len(inputs) == 118
    assert judge.summarize(inputs)['stats'] == trial.load(judge.ROOT/'results.json', set())['stats']
