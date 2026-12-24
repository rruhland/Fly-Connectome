import pytest

from scripts.continual import joint_balance_score as study
from scripts.continual.flight_lessons_score import load


def test_cl986_recompute_commands_and_detect_corruption():
    rows = study.sim.play.read(study.run.path(0))
    assert len(rows)==7
    assert sum(study.verify_balance(r)['changes'] for r in rows)>0
    row = next(r for r in rows if any(t['balance'] for t in r['trace']))
    tick = next(t for t in row['trace'] if t['balance'] and t['balance']['n'])
    tick['balance']['n'] *= -1
    with pytest.raises(AssertionError):
        study.verify_balance(row)


def test_cl986_regrade_and_motion():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    for u,entry in d['changes'].items():
        m = entry['motion']['matched']
        assert m['learner']['seconds']==m['base']['seconds']
        assert entry['change']['active']['net']==d['scores']['all']['balanced']['all_active']-d['scores']['all'][u]['all_active']
