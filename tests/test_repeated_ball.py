import json
from scripts.continual import repeated_ball_score as audit


def test_all_histories():
    g,h=audit.load(False)
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    assert dict(audit.grade(g),groups=g,hashes=h)==d
    assert len({r['seed'] for r in g['carry']})==36
    assert d['initial']['scores']['carry']['applied']==0
    assert d['repeats']['scores']['carry']['n']==24
    assert d['surprise']['scores']['carry']['n']==8


def test_memory_after_restart():
    study=audit.study
    sim=study.sim
    a,b=sim.play.read(study.path('carry',0))[2:4]
    assert a['level']!=b['level']
    with sim.play.engine(study.SCRIPT) as engine:
        step=sim.motor.prior.exchange(study.exchange(engine,a['memory']),b['sign'],b['swap'])
        for r in b['trace']:
            out=step('carry' if r['i']==-15 else None,r['obs'])
            out.pop('steps')
            assert all(r[k]==v for k,v in out.items())
        assert engine('save',None)==b['memory']
