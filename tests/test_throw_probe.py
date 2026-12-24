import json
import pytest

from scripts.continual import throw_probe_score as audit
from scripts.continual.flight_lessons_score import load


def test_camera_roll_separation():
    records = []
    for i,y in enumerate((0,1,4,9,16,25,24)):
        t = i/30
        records.append(dict(gate=dict(stamp=t,verified=i>=2,continuity=[dict(began=0.)]),
                            ball=[40+20*t-.3*y,y,10]))
    assert audit.run.falling(records[:6]) is None
    assert audit.run.falling(records)==pytest.approx(2.)
    assert audit.incoming(records)==pytest.approx(2.)
    for d in records:
        d['gate']['verified']=False
    assert audit.run.falling(records) is None


def test_carry_to_neutral_release():
    d = load(audit.ROOT/'results.json',set())
    slope = json.loads(audit.PRIOR.read_text())['slope']
    for g in range(4):
        for r in audit.sim.play.read(audit.run.path(g)):
            if r['lesson']:
                assert audit.check_lesson(r,slope)==audit.run.learn(r['detections'],slope)
            elif r['role']=='reset':
                assert r['estimate'] is None
    out = audit.grade(d['groups'],d['holds'])
    assert all(d[k]==v for k,v in out.items())
