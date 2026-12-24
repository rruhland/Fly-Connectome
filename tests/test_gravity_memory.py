import json
from scripts.continual import gravity_memory_score as audit


def test_independent_public_accumulation():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    for group in range(4):
        cases=[x for x in d['rows'] if x['group']==group]
        memory=[0.,0.]
        for r in audit.sim.play.read(audit.study.path(group)):
            j=r['offer']
            after=audit.update(r['trace'],memory)
            if j is not None:
                assert cases[j]['before']==memory and cases[j]['after']==after
                assert cases[j]['estimates']['flight']==audit.old.Vertical(memory).read(cases[j]['visual'])
            else:
                assert memory==after
            memory=after
    assert d['scores']['later']==audit.summarize([x for x in d['rows'] if x['j']])


def test_quiet_and_nonpositive_returns_do_not_start_learning():
    f=audit.study.Flight()
    packet=lambda i,v:dict(t=i/30,y=.01,z=.05,vz=v)
    f.observe(dict(allowed=True,samples=[packet(i,v) for i,v in enumerate([0,-1,-.2,0])]))
    assert not f.flying
    f.observe(dict(allowed=False,samples=[packet(4,1.)]))
    assert not f.flying
