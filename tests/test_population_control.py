import json
from scripts.continual import population_control_score as audit


def test_matches_original_controller_and_calls():
    sim=audit.sim
    results=json.loads((sim.ROOT/'results.json').read_text())
    with audit.s.play.engine(sim.SCRIPT) as engine:
        base=audit.originals(engine)
    assert len(base)==16
    assert results['checks']==audit.grade(results['scores'],results['effects'])
    for k in sim.ROLES:
        group=results['groups'][k]
        assert audit.summarize(group)==results['scores'][k]
        for f in (False,True):
            rows=audit.s.play.read(sim.path(k,f))
            assert [(r['seed'],r['flex']) for r in rows]==[(76901+j,f) for j in range(8)]
            if k in ('carry','table','rotate','iso'):
                assert [r['memory'][0]['n'] for r in rows]==[32+(j+1 if k!='table' else 0) for j in range(8)]
            for r in rows:
                assert r['trace'][-1]['i']==59
                assert audit.metrics(r,base[r['seed'],f])==group[2*(r['seed']-76901)+int(f)]


def test_restarted_carry():
    sim=audit.sim
    a,b=sim.study.play.read(sim.path('carry',True))[:2]
    with sim.study.play.engine(sim.SCRIPT) as engine:
        step=sim.study.motor.prior.exchange(sim.exchange(engine,a['memory']),b['sign'],b['swap'])
        for t in b['trace']:
            out=step('carry' if t['i']==-15 else None,t['obs'])
            out.pop('steps')
            assert all(t[k]==v for k,v in out.items())
        assert engine('save',None)==b['memory']


def test_logged_fixed_weights_are_the_actual_prior():
    sim=audit.sim
    from scripts.continual import response_population
    expected=[item['w'] for item in json.loads((response_population.ROOT/'prior.json').read_text())]
    for f in (False,True):
        for r in sim.study.play.read(sim.path('fixed',f)):
            reads=[p['readout']['weights'] for p in r['trace'] if p.get('readout')]
            assert reads and all(x==expected for x in reads)
