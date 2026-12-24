import json
import numpy as np

from scripts.continual import session_effects as learner, grip_sessions as job
from scripts.continual import session_effects_score as score


def test_only_roll_changes_after_camera_update():
    limits = np.repeat([[.03], [-1.], [1.]], 5, axis=1)
    tape = np.random.default_rng(894).uniform(-.8, .8, (46, 5))
    u = job.commands(tape, np.full(5, .98), limits, 21.)
    np.testing.assert_array_equal(u[0], tape)
    assert np.all(u[:, :4] == tape[:4])
    assert np.all(u[:, :, :4] == tape[:, :4])
    assert np.max(abs(u)) <= .8
    ramp = job.commands(np.zeros_like(tape), np.zeros(5), limits, 21.)
    np.testing.assert_allclose(np.sum(ramp[:, :, 4], axis=1)*.03, [0., .16, -.16])


def test_action_conditioned_updates_use_success_and_failure():
    practice = [[[0, 1, 0]]*12, [[0, 0, -1]]*12]
    effects = learner.fit(practice)
    for side, expected in [(1, 1), (-1, 1), (0, 2)]:
        m = learner.Belief(effects)
        m.observe(1, side)
        assert m.choose() == expected
        assert np.isclose(m.p.sum(), 1.)
        frozen = learner.Belief(effects, 'frozen')
        frozen.observe(1, side)
        np.testing.assert_array_equal(frozen.p, [.5, .5])


def test_chosen_observations_only():
    practice = [[[1, 0, 0]]*8, [[0, 1, -1]]*8]
    effects = learner.fit(practice)
    def trial(side):
        return score.play([(0, dict(side=s, awards=[[True]*3]*3)) for s in side], effects, 'update')
    original = np.zeros((12, 3), dtype=int)
    records = trial(original)
    alternative = np.ones_like(original)
    for i, row in enumerate(records):
        alternative[i, row['action']] = 0
    assert trial(alternative) == records


def test_registered_totals_and_paired_counts():
    result = json.loads((job.ROOT/'results.json').read_text())
    for name, wins, stable in [('binary', 67, 56), ('halves', 68, 57)]:
        saved = result[name]
        m = saved['records']['update']
        assert saved['passed'] and (m['legal'], m['stable']) == (wins, stable)
        d = saved['difference']['frozen']
        assert wins == 63+d['saved']-d['lost']
