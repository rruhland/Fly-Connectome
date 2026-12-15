import numpy as np
from scripts.continual import shared_stroke_score as s,shared_stroke as motor


def test_only_on_public_receipt():
    x = [-.1,.56,.82,-.14,2.82,-3.37]
    assert motor.begin(True,True,x)
    assert not any(motor.begin(*args) for args in [(False,True,x),(True,False,x),(True,True,None)])
    assert not motor.accept([0.,.6,1.1,.2,-1.,1.])
    assert not motor.accept([0.,.6,1.,-.2,-1.,1.])
    assert motor.accept([0.,.6,1.,.2,-1.,1.])


def test_preparation_capped():
    limits = np.array([[.1]*5,[-2.]*5,[2.]*5])
    ref = np.array([0.,0.,1.7,2.,-1.])
    np.testing.assert_allclose(motor.windup(ref,limits),[1.2,1.2,2.,2.,.2])


def test_dropping_entire_best_launch():
    def row(launch,leg,win):
        return dict(launch=launch,index=[0,0,leg],trials=dict(stock=dict(award=[not win]*3),early=dict(award=[win]*3)))
    r = s.score([row(11,1,True),row(11,2,True),row(12,1,False)],'early')
    assert r['margin']==1 and r['omit_best']==-1


def test_shared_results():
    assert s.report()==s._read(s.ROOT/'results.json')
