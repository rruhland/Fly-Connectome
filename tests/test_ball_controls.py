import json
from scripts.continual import ball_controls_score as audit


def test_controls():
    g,h=audit.load(False)
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    assert dict(audit.grade(g),groups=g,hashes=h)==d
    for rows in g.values():
        assert len(rows)==36
    for i in range(4):
        c=g['snapshot'][i*9:i*9+9]
        assert all(r['prior']==c[1]['lesson']['delta'] for r in c[2:])
        assert all(r['offer']==j for j,r in enumerate(c))


def test_first_change_and_reload():
    s=audit.study
    sim=audit.sim
    for role in s.ROLES:
        a,b=sim.play.read(s.path(role,1))[2:4]
        with sim.play.engine(s.SCRIPT) as engine:
            step=sim.motor.prior.exchange(audit.prev.exchange(engine,a['memory']),b['sign'],b['swap'])
            for r in b['trace']:
                out=step(role if r['i']==-15 else None,r['obs'])
                out.pop('steps')
                assert all(r[k]==v for k,v in out.items())
            assert engine('save',None)==b['memory']
