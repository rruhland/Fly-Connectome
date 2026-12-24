import json
import pytest

from scripts.continual import arc_drift_score as audit
from scripts.continual.flight_lessons_score import load


def test_remove_roll_and_skip_uninformative_arcs():
    mark = audit.run.drift.eye.Mark
    seq = [mark(i*32,i*32+15,h,.12*i-.22*h) for i,h in enumerate((5,2,4,5,5.5,4,3))]
    assert audit.run.estimate(seq)==pytest.approx(.12/.032)
    assert audit.run.estimate(seq[:4]) is None
    assert audit.run.estimate(seq[:3]+seq[5:]) is None


def test_independent_drift_and_outcomes():
    load(audit.ROOT/'screen.json',set())
    data = load(audit.ROOT/'results.json',set())
    slope = json.loads(audit.study.PRIOR.read_text())['slope']
    for g in range(4):
        assert data['changed'][g]==audit.common(g)
        last = None
        for row in audit.study.sim.play.read(audit.ROOT/f'part-{g}.json.gz'):
            last = audit.validate(row,last,row['role'],slope)
    out = audit.grade(data['groups'],data['waits'],data['holds'])
    for key in out:
        assert data[key]==out[key]
