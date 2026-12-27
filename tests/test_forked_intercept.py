"""CL1912. Causal side selection and matching between physical branches."""
import json

import numpy as np

from scripts.continual import forked_intercept as policy, forked_intercept_memory as memory
from scripts.continual import forked_intercept_score as score, forked_intercept_transfer as transfer


def optics(v, x=.2, lateral=0.):
    return [x, .3, 1.1, lateral, v, -.7]


def fixture():
    rates = np.full((2, 32, 5), .2)
    rates[1] *= -1.
    return rates, np.zeros(5), np.array([[.08]*5, [-1.]*5, [1.]*5])


def test_inward_trigger_and_side():
    assert all(policy.side(x) == 0 for x in (None, optics(-.85), optics(1.3)))
    assert policy.side(optics(-1.2)) == 1 and policy.side(optics(-1.2, lateral=-.6)) == -1


def test_preserve_common_prefix_and_ignore_later_flips():
    rates, ref, limits = fixture()
    def run(x, y):
        actor = policy.Choice(rates, True, ref, limits, weight=.75, delay=2)
        out = policy.rollout(actor, [None]*8+[x, y], ref, limits)
        assert actor.read == 8 and abs(out).max() <= .8
        return out
    front = optics(-2.)
    back = optics(-2., -.2)
    a, b = run(front, front), run(back, back)
    assert np.array_equal(a[:10], b[:10]) and not np.array_equal(a[10], b[10])
    assert np.array_equal(a, run(front, back))


def test_gate_and_missing_view():
    rates, ref, limits = fixture()
    b = memory.Bank()
    assert b.recall(ref, optics(1.), limits)[0] is None
    b.learn([[0, optics(1.), ref, ref], [0, optics(-2.), ref, ref]], *rates)
    assert b.recall(ref, None, limits)[0] is None
    assert b.recall(ref, optics(1., 1.2), limits)[0] is None
    assert b.recall(ref, optics(1.), limits)[0] is not None


def test_shift_one_leg_only():
    log = []
    for x in (.12, -.18):
        old = [x, 1., 2., 3.]
        moved = transfer.shift(lambda card, leg: old, 3, log)
        assert moved({}, 0) == old
        assert abs(moved({}, 3)[0]) < abs(x)
        assert old[0] == x and log[-1][1][1:] == old[1:]


def test_recheck_and_lost_prior_wins():
    report = json.loads(score.REPORT.read_text())
    assert all(score.digest(p) == h for p, h in report['pins'].items())
    assert report['nominal'] == [5, 3, 2, 4, 0, 3, 5]
    assert len(report['other']) == 6
    assert all(r['prior'] and not r['award'] for r in report['other'])
    assert all(r['observed'] <= r['moved'] for r in report['prefixes'])


def test_public_reissued_actions():
    records = [score.read(p) for p in (score.test.OUT, score.game.OUT, score.stress.OUT, transfer.OUT)]
    summary = score.summarize(*records, list(score.test.cases(set())))
    current = json.loads(score.REPORT.read_text())
    assert summary == {k: current[k] for k in summary}
