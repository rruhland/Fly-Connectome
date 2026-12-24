import json
from hashlib import sha256
from scripts.continual import ready_replication_score as audit


def test_fresh_orders_and_memory():
    study=audit.study
    d=json.loads((study.ROOT/'results.json').read_text())
    with study.panel():
        for g in range(4):
            cases=list(study.cases(g))
            for role in audit.run.ROLES:
                p=audit.run.path(role,g)
                assert d['hashes'][str(p)]==sha256(p.read_bytes()).hexdigest()
                rows=audit.sim.play.read(p)
                memory=[0.,0.]
                for r,(key,level,angle,j) in zip(rows,cases,strict=True):
                    assert r['seed']==key['seed'] and r['angle']==angle and r['memory']==memory
                    after=audit.run.update(role,memory,r['trace'])
                    assert r['after']==after
                    memory=after
            assert sorted(a for _,_,a,j in cases if j)==[-2.,-2.,0.,0.,2.,2.]
    for k,v in audit.grade(d['groups'],d['waits']).items():
        assert v==d[k]


def test_first_offer_freezes_even_without_observations():
    study=audit.study
    d=json.loads((study.ROOT/'results.json').read_text())
    with study.panel():
        for g,source in enumerate(d['first_sources']):
            r=audit.sim.play.read(audit.run.path('online',g))[0]
            assert source==('frozen' if r['after'][1]>1.e-8 else 'reset')
            expected=[dict(v,role='first') for v in d['groups'][source] if v['group']==g]
            assert expected==[v for v in d['groups']['first'] if v['group']==g]
