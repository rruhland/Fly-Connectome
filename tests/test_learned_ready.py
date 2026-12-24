import json
from unittest.mock import patch
from scripts.continual import learned_ready_score as audit


def test_restart_and_held_limit():
    run=audit.run
    g=1
    rows=audit.sim.play.read(run.path('online',g))
    with audit.study.optics(g),patch.object(audit.sim.motor.long_offer,'LAST',59),audit.sim.play.engine(run.SCRIPT) as engine:
        for j in (1,3,4):
            key=next(v[0] for i,v in enumerate(audit.study.cases(g)) if i==j)
            view,metrics=audit.validate(rows[j],key,engine,rows[j-1]['after'])
            assert metrics['prep_writes']<=6
            if j==3:
                assert not any(any(t['issued']) for t in view['trace'])


def test_recompute_scores_and_learned_history():
    run=audit.run
    d=json.loads((run.ROOT/'results.json').read_text())
    for k,v in audit.grade(d['groups'],d['waits']).items():
        assert d[k]==v
    for i in range(4):
        cases={k:audit.sim.play.read(run.path(k,i)) for k in run.ROLES}
        for k,r in cases.items():
            assert r[0]['trace']==cases['reset'][0]['trace']
            assert all(a['after']==b['memory'] for a,b in zip(r,r[1:]))
            if k=='reset':
                assert not any(any(t['prefix']['origin']) for t in r)
            if k=='frozen':
                assert all(t['after']==r[0]['after'] for t in r)
