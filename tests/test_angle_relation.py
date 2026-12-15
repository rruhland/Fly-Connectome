import numpy as np
from scripts.continual import angle_relation as m,angle_relation_score as j


def test_angular_reference_and_shift_invariance():
    class Practice:
        def predict(self,f,role):
            return np.tile(np.array([[.1,.8,.1],[.8,.1,.1],[.1,.1,.8]]),(3,1,1))
    for delta in [0.,3.]:
        w = m.Relation(Practice(),'online',.16)
        assert w.choose(delta)==0
        for _ in range(4):
            w.write(delta,None,0,0)
            w.write(delta+.16,None,0,-1)
        assert np.isclose(w.prob.sum(),1.)
        assert w.choose(delta)==0
        assert w.choose(delta-.16)==1
        assert w.choose(delta+.16)==2


def test_history_replay():
    a = j.report()
    b = j._read(j.ROOT/'results.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
