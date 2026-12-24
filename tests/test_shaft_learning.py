import json
from math import isclose

import pytest

from scripts.continual import shaft_learning_score as pilot, shaft_transfer_score as transfer
from scripts.continual.flight_lessons_score import load


def test_no_lesson_without_a_new_flight():
    model = pilot.trial.Steering('broad', [0]*5)
    phase = dict(n=1, cue=None)
    for i in range(15):
        label = model.update([0]*3, dict(y=.05, vy=.1), phase, dict(h=.5, aim=1.), True)
        assert label is None and model.coefficient() == 0
    assert model.update([0]*3, None, dict(n=1, cue=dict(rise=1.6)), None, True) is None
    for i in range(2):
        assert model.update([0]*3, dict(y=.05, vy=.1), dict(n=2, cue=None), None, True) is None
    assert model.coefficient() == 0
    m = model.update([0]*3, dict(y=.05, vy=.1), dict(n=2, cue=None), None, True)
    assert m['source'] == 14 and m['measured'] == 0 and m['coefficient'] > 0


def test_rebuild_every_lesson_and_comparison():
    d = load(pilot.ROOT/'results.json', set())
    by_role = {k: [] for k in pilot.ROLES}
    for g in range(4):
        previous = pilot.job.sim.play.read(pilot.prior.ROOT/f'part-{g}.json.gz')
        refs = {r['seed']: r for r in previous if r['role'] == 'broad'}
        for r in pilot.job.sim.play.read(pilot.ROOT/f'part-{g}.json.gz'):
            by_role[r['role']].append(pilot.validate(r, refs[r['seed']]))
    assert by_role == d['records']
    result = pilot.grade(d['groups'], d['waits'], d['holds'])
    assert result['advance'] == ['broad'] and result['delivery']
    assert result['checks'] == d['checks']
    assert result['scores']['broad']['all_active'] == 72


def test_policy_carries_while_effect_fit_and_encoder_history_reset():
    make = transfer.study.stream((.002, .006))
    first = make('broad', [0]*5)
    assert first.coefficient() == 3
    first.policy_xy = .01
    first.scale_xy = .2
    first.update([0]*3, None, dict(n=0), None, False)
    next_drop = make('broad', [0]*5)
    assert next_drop.coefficient() == pytest.approx(5)
    assert not next_drop.pitch and next_drop.scale_xy == next_drop.scale_xx
    assert make('locked', [0]*5).coefficient() == 3
    assert make('reset', [0]*5).coefficient() == 0
    assert transfer.study.stream((.002, .006))('broad', [0]*5).coefficient() == 3


def test_transfer_receipts_and_decision():
    d = load(transfer.ROOT/'results.json', set())
    xx, xy = transfer.study.archive()
    for g in range(4):
        rows = pilot.job.sim.play.read(transfer.ROOT/f'part-{g}.json.gz')
        assert transfer.audit(rows) == d['records'][g]
        carry = [r for r in d['records'][g] if r['role']=='broad']
        assert isclose(carry[0]['first'], xy/xx)
        for a, b in zip(carry, carry[1:]):
            assert isclose(a['last'], b['first'])
        assert len({(r['flex'], r['level']) for r in rows if r['level'] is not None}) == 4
    result = transfer.grade(d['groups'], d['waits'], d['holds'])
    assert result['contrasts'] == d['contrasts']
    assert result['memory'] == d['memory']
