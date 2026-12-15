import numpy as np
from scripts.continual import goal_response as g


def test_mistake_is_negative_survival_evidence_only():
    design = g.design(np.ones((1,6)))
    net = g.Response()
    x = tuple(v[0,1] for v in design)
    net.observe(x,1,False,False)
    assert x[0]@net.b[0]<0 and not net.b[1].any()
    net.observe(x,1,True,False)
    assert x[1]@net.b[1]<0 and not net.b[0].any()


def test_first_decision_reuses_no_test_outcomes():
    x = g.design(np.zeros((150,6)))
    y = np.tile([True,False],(150,1))
    def trial(first):
        y[148] = first
        return g.play('shared',x,np.zeros(87,int),-1,[148,149],[1,1],lambda i,j,goal:tuple(y[i]))
    assert trial((True,True))[0]==trial((False,False))[0]


def test_recount():
    saved = g._read(g.ROOT/'results.json')
    result = g.report()
    for v in (saved,result):
        v.pop('cpu')
    assert saved==result
    assert result['gates']==dict(reuse=True,update=False,camera=True,behavior=True)
