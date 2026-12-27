"""CL1897. Direct actuator perturbation, archived comparators and credit."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import rally_sensitivity as probe, rally_sensitivity_panel as panel
from scripts.continual import rally_sensitivity_score as score


def dummy():
    return SimpleNamespace(requests=[], step=lambda: np.zeros(5),
                           player=SimpleNamespace(bank=SimpleNamespace(limits=np.ones((3, 5))*.03)))


@pytest.mark.parametrize('sign', [-1, 1])
def test_one_count_no_other_changes(sign):
    actor = dummy()
    changes = probe.instrument(actor, sign)
    np.testing.assert_array_equal(actor.step(), np.zeros(5))
    assert not changes
    actor.requests.append({})
    u = np.asarray([actor.step() for _ in range(12)])
    np.testing.assert_array_equal(u[:, 1:], np.zeros((12, 4)))
    assert np.count_nonzero(u[:, 0]) == probe.WIDTH
    assert sum(changes) == pytest.approx(sign)
    assert u[:, 0].sum()*.03 == pytest.approx(sign*probe.COUNT)


def test_bound_and_no_mutation():
    x = np.ones(5)*.8
    np.testing.assert_array_equal(probe.adjust(x, .03, 1), x)
    assert probe.adjust(x, .03, -1)[0] < x[0]
    assert x[0] == .8
    with pytest.raises(ValueError):
        probe.adjust(x, .03, 0)


def test_omission_removes_biggest_gain():
    assert score.compare([7, 3, 0], [1, 3, 4]) == dict(
        net=2, longer=1, shorter=1, gains=6, losses=4, omit_best=-4)
    assert score.compare([1], [2])['omit_best'] == -1


def test_refuses_terminal_credit_for_missing_offers():
    with pytest.raises(AssertionError):
        score.paid(dict(points=[], requests=[{}], returns=1))


def test_hindsight_archive():
    report = json.loads(panel.REPORT.read_text())
    assert panel.digest(probe.PLAN) == probe.LOCK
    assert len(report['rows']) == 24
    assert all(r['best'] == max(r['scores'].values()) for r in report['rows'])
    assert all(r['identical'] == (len(r['groups']) == 1) for r in report['rows'])
    assert report['summary']['median'] == np.median(report['summary']['best'])


def test_only_complete_triples():
    report = json.loads(probe.RESULT.read_text())
    assert score.digest(score.PLAN) == score.LOCK
    rows, s = report['rows'], report['summary']
    assert s['n'] == sum(r['sign'] == 1 for r in rows)
    assert all(set(r['sign'] for r in rows if r['i'] == i) == {0, -1, 1} for i in range(s['n']))
    assert all(r['frozen_leg'] is None or r['frozen_leg'] >= 0 for r in rows)
    assert all(score.digest(k) == v for k, v in report['pins'].items())
    assert s['fragile'] == (s['n'] >= 3 and s['openings'] and 2*s['large'] >= s['n'])


def test_frozen_credit():
    from scripts.continual import rally_sensitivity_freeze as freeze
    data = score.read(freeze.OUTPUT)
    assert score.digest(freeze.PLAN) == freeze.LOCK
    assert all(score.digest(k) == v for k, v in data['pins'].items())
    assert [r['sign'] for r in data['rows']] == [0, 1, -1][:len(data['rows'])]
    for row in data['rows']:
        assert panel.judge(row['game']) == row['check']
        assert len(score.paid(row['game'])) == row['game']['returns']+1


def test_figure_matches():
    from scripts.continual import rally_sensitivity_chart as chart
    assert chart.render(json.loads(probe.RESULT.read_text())) == (probe.ROOT/'games.svg').read_text()
