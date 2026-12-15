import numpy as np
from scripts.continual import associated_score as j,associated_changes as c


def test_body_prediction():
    p = c.Memory('online')
    for _ in range(5):
        for b in (0,1,1,0):
            p.write(b,1-b,True)
            np.testing.assert_allclose(p.weight.sum(),1.)
    assert p.late(1)==2 and p.late(0)==1
    assert p.weight[1]>.95


def test_suppression_ignores_entire_update():
    p = c.Memory('wins')
    p.write(1,1,False)
    assert p.last is None and p.early()==0 and p.late(1)==2
    np.testing.assert_array_equal(p.count,1.)


def test_report():
    a,b = j.report(),j._read(j.ROOT/'results.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
