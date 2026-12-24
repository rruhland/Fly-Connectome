import json
from scripts.continual import early_revision_score as audit


def test_outcomes_waits_and_optical_causality():
    g,w,h=audit.load(False)
    assert dict(audit.grade(g,w),groups=g,waits=w,hashes=h)==json.loads((audit.study.ROOT/'results.json').read_text())
    assert all(len(v)==24 for v in g.values())
    for waits in w.values():
        assert len(waits)==4
        assert not any(x['allowed'] or x['wrote'] or x['changed'] for x in waits)


def test_restart_after_held_descent():
    study=audit.study
    rows=audit.sim.play.read(study.path('carry',1))
    assert rows[3]['offer'] is None and rows[2]['memory']==rows[3]['memory']
    row=rows[4]
    with audit.sim.play.engine(study.SCRIPT) as engine:
        step=audit.sim.motor.prior.exchange(study.exchange(engine,rows[3]['memory']),row['sign'],row['swap'])
        for x in row['trace']:
            out=step('carry' if x['i']==-15 else None,x['obs'])
            out.pop('steps')
            assert all(x[k]==v for k,v in out.items())
        assert engine('save',None)==row['memory']
