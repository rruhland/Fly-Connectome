"""CL1888. Preserve the optical boundary and chosen-action credit."""
import json

import numpy as np
import pytest

from scripts.continual import rally_experience as policy
from scripts.continual import rally_experience_score as score


def curve(gaps):
    return np.where(gaps < .02, .98, .02)


def test_change_only_observed_horizontal_position():
    f = np.array([.2, .3, .4, 1., 2., 3.])
    result = policy.translate(f, .05)
    assert result[0] == .25 and f[0] == .2
    np.testing.assert_array_equal(f[1:], result[1:])


def test_geometry_for_same_endpoint_under_each_alignment():
    class Arm:
        def pose(self, q):
            np.testing.assert_array_equal(q, np.ones(5))
            return np.array([[0., -2., 0., 0., 1., 0.]])
    gaps = policy.radii(Arm(), np.zeros(3), np.ones(5),
                        np.array([.05, 0., .4, 2., -3., 1.]), np.zeros(11))
    np.testing.assert_allclose(gaps, [.05, .1, 0.])


def test_kernel_counts_and_missing_support():
    samples = [(.04, True)]*3 + [(.04, False)]
    p = policy.Curve(samples)(np.array([.04, 10.]))
    np.testing.assert_allclose(p, [.7, .5])


def test_direction_and_normalization():
    learner = policy.Belief(curve)
    reverse = policy.Belief(curve, 'reverse')
    for m in learner, reverse:
        assert m.choose() == 0
        m.observe(np.array([.05, .1, 0.]), True)
        assert m.p.sum() == pytest.approx(1.)
        assert np.all(m.p >= .05*policy.PRIOR)
    assert learner.choose() == 2 and reverse.choose() == 1


def test_fault_can_overrule_center():
    learner = policy.Belief(curve)
    learner.observe(np.array([0., .1, 0.]), False)
    assert learner.choose() == 1


@pytest.mark.parametrize('mode,legal', [('wins', False), ('faults', True),
                                         ('frozen', True), ('frozen', False)])
def test_unlearned_credit(mode, legal):
    learner = policy.Belief(curve, mode)
    learner.observe(np.array([.05, .1, 0.]), legal)
    np.testing.assert_array_equal(learner.p, policy.PRIOR)


def test_episode_boundary_changes_only_reset():
    gap = np.array([.05, .1, 0.])
    learners = [policy.Belief(curve, role) for role in ('carry', 'reset', 'latest')]
    for m in learners:
        m.observe(gap, True)
        m.start()
    assert [m.choose() for m in learners] == [2, 0, 2]
    for m in learners:
        m.observe(gap, True)
    np.testing.assert_array_equal(learners[1].p, learners[2].p)
    assert learners[0].p[2] > learners[2].p[2]


def test_chosen_only_and_no_lookahead():
    def row(award):
        return dict(leg=1, wins=[[award, None, None]], distances=[[.05, .1, 0.], None, None])
    changed = dict(leg=1, wins=[[None, None, False]], distances=[None, None, [.1, 0., .05]])
    h = list(policy.history([row(True), changed], curve, 'carry', 'stress'))
    fail = list(policy.history([row(False)], curve, 'carry', 'stress'))
    assert h[0]['pre'] == fail[0]['pre'] and h[0]['k'] == fail[0]['k'] == 0
    assert h[1]['k'] == 2


def test_held_results_never_teach_curve():
    rows = [dict(panel=909, wins=[[True]], distances=[[.04]]), dict(panel=914)]
    assert policy.practice(rows)(np.array([.04]))[0] == pytest.approx(.75)


def test_precommitment_and_archived_gate():
    assert score.digest(policy.PLAN) == policy.LOCK
    report = json.loads(policy.REPORT.read_text())
    assert sum(report['practice']) <= 159*5
    n = sum(streams['stress']['n'] for streams in report['panels'].values())
    assert report['checks'] == 159*6 + n*19
    assert all(score.digest(path) == h for path, h in report['pins'].items())
    if '1102' in report['panels']:
        assert report['gate']['carry'] >= report['gate']['frozen']+2
    for streams in report['panels'].values():
        for s in streams.values():
            assert s['roles']['carry']['legal'] == sum(a['legal'] for a in s['trajectory'])
            for name, r in s['roles'].items():
                assert r['stable'] <= r['legal'] <= r['hits'] <= s['n']
                assert s['carry_vs'][name]['net'] == s['roles']['carry']['legal']-r['legal']
                assert sum(b['n'] for b in r['blocks']) == s['n']


def test_cycle_and_displacement_model():
    from scripts.continual import rally_experience_credit as credit

    rows = [dict(wins=[[False, True, True]])]*3
    table = np.array([.25, .1, .99, .9, .25])
    for name, expected in (('cycle_left', 1), ('cycle_right', 2), ('table', 1)):
        log = list(credit.baseline(rows, 'stress', name, table))
        assert log[0]['k'] == 0 and log[1]['k'] == expected


def test_selective_omission_restores_previous_belief():
    from scripts.continual import rally_experience_credit as credit

    assert credit.omit(dict(pre=[.2, .2, .6])) == 2
    assert credit.omit(dict(pre=[.4, .41, .19])) == 0
    assert score.digest(credit.PLAN) == credit.LOCK


@pytest.mark.parametrize('level', [-60, -40, 40, 60])
def test_direction_schedule_at_boundaries(level):
    from scripts.continual import rally_experience_cross as cross
    assert score.digest(cross.PLAN) == cross.LOCK
    assert [cross.shift(level, i) for i in (0, 7, 8, 15, 16, 23)] == [
        sign*level/1000 for sign in (1, 1, -1, -1, 1, 1)]


def test_secondary_result_hashes_and_choices():
    from scripts.continual import rally_experience_credit as credit
    from scripts.continual import rally_experience_cross as cross
    for artifact in (cross.REPORT, credit.OUT):
        assert all(score.digest(path) == h for path, h in
                   json.loads(artifact.read_text())['pins'].items())
    records = json.loads(cross.REPORT.read_text())['records']
    for r in records.values():
        assert set(map(int, r['scores'])) == set(cross.LEVELS)
        for result in r['scores'].values():
            assert result['supplied']['aligned'] == r['n']
            assert result['frozen']['aligned'] == 0
            for entry in result.values():
                assert len(entry['decisions']) == r['n']
                assert entry['gained']-entry['lost'] == entry['vs']['frozen']['net']


def test_frozen_diagnostic_is_a_likelihood_ratio():
    from scripts.continual import rally_experience_evidence as evidence
    g = [.05, .1, 0.]
    win = evidence.log_advantage(curve, g, True, 2)
    loss = evidence.log_advantage(curve, g, False, 2)
    np.testing.assert_allclose(win, [np.log(49), np.log(49)])
    np.testing.assert_allclose(win, -loss)
    assert score.digest(evidence.PLAN) == evidence.LOCK
    assert all(score.digest(path) == h for path, h in
               json.loads(evidence.OUT.read_text())['pins'].items())
