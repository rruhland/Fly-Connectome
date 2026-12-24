import json
from scripts.continual import fresh_grips_score as audit
from scripts.continual.flight_lessons_score import load


def test_signed_update_and_effect_of_zero():
    m = audit.run.Calibration('direction',3.)
    assert m.update([0,0,0],-.4)==-1.75
    assert m.update([0,1,0],None)==-1.75
    assert m.update([0,1,0],0)==-1.
    assert m.update([0,1,0],.01)==.75
    assert audit.run.target(-100)==11
    assert audit.run.target(100)==-11


def test_carry_and_matched_commands():
    d = load(audit.ROOT/'results.json',set())
    for g in range(4):
        memory = {k:audit.run.Calibration(k,json.loads(audit.PRIOR.read_text())['slope']) for k in audit.ROLES}
        anchors = {}
        for r in audit.sim.play.read(audit.ROOT/f'part-{g}.json.gz'):
            k = r['role']
            v = (audit.arc.original if k=='complete' else audit.arc.speed)(r)
            assert v==r['drift'] and r['estimate']==memory[k].estimate
            cmd = r['prefix']['origin']
            assert memory[k].update(cmd,v)==r['after']
            seed = (r['seed'],tuple(cmd))
            ref = anchors.setdefault(seed,r)
            assert ref['trace']==r['trace'] and r['source']==ref['role']
    out = audit.grade(d['groups'],d['waits'],d['holds'])
    assert all(d[k]==v for k,v in out.items())
