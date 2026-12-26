"""Verify CL1504's public observation boundary and archived paired decisions."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import lesson_identity as learner, lesson_identity_score as study


def test_equal_launch_weight_and_one_neighbor_per_launch():
    x = np.zeros((6, 6))
    y = np.zeros((6, 2, 2), bool)
    y[1:3] = True
    y[4, 1, 0] = True
    prior = learner.Prior.fit(x, y, [0, 0, 0, 1, 2, 3])
    expected = (.5 + 2/3 + np.array([[0, 0], [1, 0]]))/5
    np.testing.assert_allclose(prior.value, expected)
    np.testing.assert_allclose(prior.estimates(x[0], 0, 'conditional'),
                               (np.array([0, 1]) + 2*expected[:, 0])/6)
    with pytest.raises(ValueError):
        learner.Prior.fit(x, y.astype(int), [0, 0, 0, 1, 2, 3])
    with pytest.raises(ValueError):
        learner.Prior.fit(x, y, [0, 0, 0, 0, 2, 3])


def test_posterior_before_hazard_and_restricted_evidence():
    prior, rows = study.split(study.load())
    cue = rows[0]['key']
    agent = learner.Memory(prior, 'global')
    success = prior.value[:, 0]
    p = agent.observe(cue, 0, False)
    assert p == pytest.approx((1-success[1])/(2-success.sum()))
    assert agent.probability == pytest.approx(.1+.8*p)
    with pytest.raises(ValueError):
        agent.observe(cue, 0, 1)
    for role, ignored in [('wins', False), ('faults', True)]:
        agent = learner.Memory(prior, role)
        agent.probability = .7
        assert agent.observe(cue, 1, ignored) == .7
        assert agent.probability == pytest.approx(.66)


def test_launch_leakage_and_split():
    rows = study.load()
    prior, held = study.split(rows)
    assert len(held) == 59 and len(prior.cues) == 34
    assert len(set(r['id'] for r in held)) == 16
    rows[-1]['id'] = rows[0]['id']
    with pytest.raises(ValueError):
        study.split(rows)


def test_both_orders_removed_for_best_launch():
    a = [dict(id=i, order=j, leg=0, action=0, legal=(i != 8))
         for i in (3, 5, 8) for j in (0, 1)]
    b = [dict(t, action=1, legal=t['id'] == 8 and t['order'] == 0) for t in a]
    score = study.contrast(a, b)
    assert score['changes'] == 6
    assert len(score['gained']) == 4 and len(score['lost']) == 1
    assert score['trimmed'] == 1


def test_practice_value_cannot_switch_within_transition_range():
    prior, _ = study.split(study.load())
    stock, medium = prior.value[:, 0] - prior.value[:, 1]
    crossover = stock/(stock-medium)
    assert crossover == pytest.approx(1/39)
    assert prior.choice(0.) == 0
    assert prior.choice(.1) == prior.choice(.9) == 1


def test_primary_archive_and_pins():
    saved = json.loads((study.ROOT/'results.json').read_text())
    assert saved.pop('cpu') > 0
    assert all(study.digest(Path(k)) == v for k, v in saved.pop('pins').items())
    assert saved == study.score()
    assert saved['decision'] == 'stop'
    full = saved['alternative']['all']
    assert full['ceilings'] == dict(known=63, known_stable=48, best=63, best_stable=49)
    assert full['roles']['conditional']['second'] == 118
    assert full['roles']['conditional']['legal'] == 54
    assert full['roles']['conditional']['stable'] == 34
    for name in ('alternative', 'expanded'):
        pooled = saved[name]['lesson']['pooled']
        assert pooled['conditional']['n'] == 60
        assert pooled['conditional']['brier'] < pooled['global']['brier']
        assert pooled['global']['changes'] == 0
