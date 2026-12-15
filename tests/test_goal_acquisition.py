import numpy as np
from scripts.continual import goal_acquisition as j


def test_probe_is_read_only_and_matches_scalar_choices():
    x = j.g.design(np.arange(36).reshape(6,6)*.05)
    ids = np.arange(6)
    model = j.train(x,np.ones((6,5),int),ids,ids%5,'all',ids)
    before = [a.copy() for a in model.a+model.b]
    for goal in (-1,1):
        choices = [model.choose((x[0][i],x[1][i]),goal) for i in ids]
        np.testing.assert_array_equal(choices,j.probe(model,x,ids,goal))
    for a,b in zip(before,model.a+model.b,strict=True):
        np.testing.assert_array_equal(a,b)


def test_recount_and_strict_rules():
    saved = j._read(j.ROOT/'results.json')
    result = j.report()
    for v in (saved,result):
        v.pop('cpu')
    assert saved==result
    a,b = [result['panels'][k] for k in ('later','rapid')]
    assert a['practice'] and not b['practice']
    assert not a['online'] and b['online']
    assert a['retention'] and not b['retention']
    assert .899<b['after87']['survival']<.90
