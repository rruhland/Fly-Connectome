import json
from pathlib import Path

import pytest

from scripts.continual import rebound_power as job, rebound_power_score as score


def test_alternating_order_and_held_wait():
    roster = [list(job.room.jobs(g)) for g in job.room.ROOMS]
    levels = [[case[1] for case,d in batch] for batch in roster]
    assert {row[0] for row in levels[:2]} == {row[0] for row in levels[2:]} == {.72,.82}
    for a,b,c,d,e,f,h in levels:
        assert a==b==f==h and c==e and a!=c and d is None
    assert len({c[0]['seed'] for batch in roster for c,d in batch})==28


def test_rebuild_coefficients_and_refuse_delayed_state_change():
    rows = job.sim.play.read(job.path(0))
    state = dict.fromkeys(job.ROLES)
    for row in rows:
        k = row['role']
        state[k] = score.memory(row,state[k])
    r = next(r for r in rows if r['role']=='both' and r['before'] is not None)
    r['before'] = None
    with pytest.raises(AssertionError):
        score.memory(r,.72)
    n = next(t['readout'] for t in r['trace'] if t['readout'])
    n['change'][0] += .01
    with pytest.raises(AssertionError):
        score.validate(n)


def test_controls_and_outcomes():
    data = json.loads((job.ROOT/'results.json').read_text())
    for p,h in data['hashes'].items():
        assert score.base.digest(Path(p)) == h
    assert all(data[k]==v for k,v in score.grade(data['groups'],data['waits'],data['holds']).items())
    for k in job.ROLES:
        assert len(data['groups'][k])==24 and len(data['waits'][k])==4
        assert all(not w['allowed'] and not w['wrote'] for w in data['waits'][k])
        if k in ('both','carry','wrong'):
            assert all(r['change'] is None for r in data['groups'][k] if r['prior'] is None)
