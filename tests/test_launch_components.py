import json
from scripts.continual import launch_components_score as audit


def test_intervention_counts_and_recovery():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    groups,h=audit.load(False)
    assert dict(audit.grade(groups),groups=groups,hashes=h)==d
    for k in audit.study.ROLES:
        assert len(groups[k])==16
        assert all(r['motion_ms'] is None or r['motion_ms']>0 for r in groups[k])


def test_post_collision_commands_and_receipts():
    study=audit.study
    sim=audit.sim
    from unittest.mock import patch
    rows,_,_=audit.audit.part(0,study)
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(audit.teacher.SCRIPT) as engine:
        for r,(_,src,donor,k) in zip(rows[:4],study.cases(0)):
            with patch.object(sim.play.desk,'World',study.law(k,donor['contacts'][1]['outgoing'])):
                audit.audit.verify(r,audit.teacher.exchange(engine,src['plan']))
