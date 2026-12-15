import numpy as np
from scripts.continual import action_credit as c,action_credit_score as j


def test_selective_writes():
    class Practice:
        def predict(self,f,role):
            return np.array([[[.1,.6,.3],[.2,.2,.6],[.2,.6,.2]]]*3)
    w = c.Wrist(Practice(),'online')
    w.write(.5,None,2,0)
    assert not w.keys
    w.write(.5,None,2,1)
    np.testing.assert_allclose(w.read(.5),[.375,.375,.25])
    w.write(.5,None,0,0)
    assert w.read(.5)[0]>w.read(.5)[1]


def test_empty_and_partial_calibration():
    w = c.Wrist(None,'frozen')
    w.calibrate(np.zeros((4,3)),np.zeros((4,6)),np.ones((4,3)),())
    assert w.choose(.4)==0
    w.write(.4,None,0,1)
    assert not w.keys


def test_feedback_histories():
    a = j.report()
    b = j._read(j.ROOT/'results.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
