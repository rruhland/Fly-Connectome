import json

import numpy as np
import pytest

from scripts.continual import smooth_recovery as study, smooth_recovery_score as score


def test_recovery_ramp_exact_bounded_and_monotonic():
    stride = np.linspace(.03, .07, 5)
    cap = np.linspace(.015, .065, 5)
    for delta in (np.zeros(5), np.array([-.2, 0., .101, -.003, 1.])):
        u = study.trajectory(delta, cap, stride)
        np.testing.assert_allclose((stride*u).sum(0), delta, atol=1.e-14)
        assert (delta*u >= 0).all() and abs(u).max() <= .8
        assert (abs(u)*stride <= cap+1.e-14).all()
        assert (abs(np.diff(np.vstack([np.zeros(5), u, np.zeros(5)]), axis=0)) <= .2+1.e-14).all()


def test_speed_samples_stop_at_new_cue_and_serve():
    def point(base):
        return dict(obs=[[False, None, [base+.025*i]*5, [base]*5] for i in range(10)])
    g = dict(points=[point(1.), point(5.)], requests=[dict(tick=0, recovery=3), dict(tick=8),
                                                      dict(tick=10, recovery=13)])
    np.testing.assert_allclose(study.speeds([g]), .025)
    rows = score.measure(g)
    assert [r['duration'] for r in rows] == [5, 6]
    assert rows[0]['error'] == pytest.approx(.2)
    assert rows[1]['error'] is None and max(r['peak'] for r in rows) < 1.e-8


def test_transition_included_and_mismatched_opening_rejected():
    def game(early):
        q = [0., 0., 0., 0., .01, .02, .03]
        p = dict(obs=[[False, None, [x]*5, [0.]*5] for x in q], card=1,
                 actions=[0, early, 0, 1, 1, 1, 1], events=[])
        return dict(points=[p], requests=[dict(tick=0, recovery=3)])
    assert score.measure(game(0))[0]['peak'] == pytest.approx(np.sqrt(5)*.01*60**3)
    with pytest.raises(AssertionError):
        score.paired(game(0), game(1))


def test_reproduce_paired_recovery_scores():
    result = json.loads((study.ROOT/'results.json').read_text())
    old = json.loads((study.source.ROOT/'results.json').read_text())['stats']['carry']
    assert len(result['rows']) == 24
    for k in ('base', 'smooth'):
        assert score.summarize([r[k][0] for r in result['rows']]) == result['shared'][k]
        assert score.summarize([x for r in result['rows'] for x in r[k]]) == result['full'][k]
    assert result['comparison']['passed'] == score.passed(old, result['stats'], result['shared'])
