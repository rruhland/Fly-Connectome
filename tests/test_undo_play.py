import json
from scripts.continual import undo_play_score as audit
from scripts.continual.flight_lessons_score import load


def test_reconstruct_direct_commands_and_delayed_feedback():
    model = json.loads(audit.MODEL.read_text())
    d = load(audit.ROOT/'results.json',set())
    results = {(r['seed'],k):r['undo'] for k in audit.ROLES for r in d['groups'][k]}
    for g in range(4):
        for r in audit.sim.play.read(audit.run.path(g)):
            out = audit.audit_updates(r,model)
            if r['level'] is not None:
                assert out==results[r['seed'],r['role']]
            else:
                assert not any(out.values())


def test_regrade_motion_and_play():
    d = load(audit.ROOT/'results.json',set())
    for k in audit.ROLES:
        v = d['changes'][k]['original']['motion']['matched']
        assert v['learner']['seconds']==v['base']['seconds']
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits'],d['holds']).items())
