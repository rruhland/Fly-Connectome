import json
from scripts.continual import drift_ready_score as audit
from scripts.continual.flight_lessons_score import load


def test_learned_response_and_memory():
    prior = json.loads(audit.PRIOR.read_text())
    assert audit.study.train()==prior
    for role in audit.ROLES:
        m = audit.study.Memory(role,3.)
        assert m.update([0,0,0],None) is None
        a = m.update([0,0,0],6.)
        assert a==(None if role=='reset' else 2.)
        assert m.update([0,-2,0],None)==a
        assert m.update([0,-2,0],-9.)==(-1. if role=='broad' else a)


def test_history_and_regrade():
    data = load(audit.ROOT/'results.json',set())
    slope = json.loads(audit.PRIOR.read_text())['slope']
    for g in range(4):
        state = dict.fromkeys(audit.ROLES)
        for row in audit.sim.play.read(audit.study.path(g)):
            role = row['role']
            state[role] = audit.validate(row,state[role],role,slope)
    out = audit.grade(data['groups'],data['waits'],data['holds'])
    for key in out:
        assert data[key]==out[key]
