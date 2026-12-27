"""CL1732. Practice isolation, public choices and preservation of native grades."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import moving_pairs as motor
from scripts.continual import moving_pairs_choice as choice, moving_pairs_score as study


def test_receipts_never_change_the_other_action():
    prior = [(.080, .050, False, True)]
    learner = motor.Receipt(prior, 'online')
    use, p, q = learner.decide(.08, .05)
    assert use and (p, q) == (.25, .75)
    learner.observe(True, .05, False)
    assert learner.decide(.08, .05) == (True, .25, .5)
    assert learner.decide(.055, None) == (False, None, None)
    assert motor.Receipt([], 'online').decide(.08, .05) == (False, .5, .5)
    learner.reset()
    assert learner.decide(.08, .05) == (True, p, q)


def test_cue_requires_exactly_one_outcome():
    actor = choice.Ending(None, None, None, None, None, [])
    with pytest.raises(RuntimeError):
        actor.observe(True)
    actor.pending = (False, .01)
    with pytest.raises(RuntimeError):
        actor.choose(None, None, None, None)
    actor.observe(False)
    assert actor.learner.memories == [[(.01, False)], []]


def test_unseen_outcomes_cannot_affect_single_receipt_choices():
    prior = [(.08, .04, False, True)]
    rows = [dict(gap=.08, radius=.04, leg=i+1, legal=[True, False]) for i in range(6)]
    chosen = study.replay(rows, prior, 'online')
    for r, c in zip(rows, chosen, strict=True):
        r['legal'][not c[0]] = not r['legal'][not c[0]]
    assert study.replay(rows, prior, 'online') == chosen


def test_practice_and_held_cuts():
    root = study.ROOT
    practice = study.load(study.NATIVE)
    scores = study.load(root/'results.json.gz')
    for a in (practice, scores, json.loads((root/'capture.json').read_bytes()),
              json.loads((root/'checks.json').read_bytes())):
        for k, v in a['pins'].items():
            assert sha256(Path(k).read_bytes()).hexdigest() == v
    training = [r for r in practice['rows'] if r['panel'] == 909]
    assert len(training) == 24 and len({r['id'] for r in training}) == 13
    evaluated = scores['direct']['rows']
    assert len(evaluated) == 228 and len({r['id'] for r in evaluated}) == 48
    assert not {r['id'] for r in training}.intersection(r['id'] for r in evaluated)
    assert sum(r['gap'] > .055 for r in evaluated) == 71
    for r in practice['rows']:
        count = 3 if r['panel'] == 909 else 2
        rates = np.asarray(r['rates'])[:count]
        assert np.isfinite(rates).all() and np.max(abs(rates)) <= .8
        assert np.all(rates[:, :r['lead']] == rates[:1, :r['lead']])
        assert all(q[:r['lead']+1] == r['q'][0][:r['lead']+1] for q in r['q'][:count])
        assert np.any(rates[0, :r['lead']] != 0)
        if r['id'] == 11580 and r['leg'] == 5:
            assert r['hit'] == [False, True]
            assert r['legal'] == [False, True] and r['shifted'] == [True, True]


def test_choice_and_practice_deletion():
    data = study.load(study.ROOT/'results.json.gz')['direct']
    for mode in study.RECEIPTS:
        decisions = study.replay(data['rows'], data['prior'], mode)
        assert [list(x) for x in decisions] == data['decisions'][mode]
    assert not any(data['advance'].values())
    assert data['stats']['all']['online']['legal'] == dict(total=183, gained=1, lost=0, miss_rescues=1)
    checks = json.loads((study.ROOT/'checks.json').read_bytes())
    assert all([11580, 5] in v['changed'] for v in checks['practice_deletion'])
    assert [v['omit'] for v in checks['practice_deletion'] if v['stats']['legal']['lost']] == [3691]
