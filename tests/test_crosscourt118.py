from types import SimpleNamespace
import numpy as np
import pytest

from scripts.continual import crosscourt118 as ctrl
from scripts.continual import crosscourt118_fit as fit
from scripts.continual import crosscourt118_score as score


def call(lag,delta,use=True):
    f=np.array([.2,1.,.5,.2,-2.,.5])
    key=f.copy()
    key[2]+=delta-4./60.
    late=SimpleNamespace(use=use,stroke=SimpleNamespace(reads=[(4,key)]))
    q=[0.,.6,-.8]
    requested=[0.,.6,-.8-lag]
    return ctrl.Choice(.30,True,True).decide(late,f,q,requested)


def test_driving_when_far_from_the_command():
    assert call(.40,0.)
    assert not call(-.40,0.)
    assert not call(.40,0.,False)


def test_same_clock_and_waiting():
    assert not call(.20,.03)
    assert call(.20,-.081)
    with pytest.raises(ValueError):
        call(.20,.07,None)


def test_training_and_action_conditions_agree():
    x=np.array([[.29,.06,1.],[.31,.06,0.],[.31,.06,1.],[.22,.09,1.]])
    result=fit.apply(x,ctrl.Choice(.30,True,True))
    assert list(result)==[call(l,d,bool(u)) for l,d,u in x]


def test_reject_bad_inputs():
    with pytest.raises(ValueError):
        ctrl.Choice(-1.,True,True)
    with pytest.raises(ValueError):
        call(np.nan,0.)


def test_account_for_displaced_awards_and_unused_options():
    def option(win):
        return dict(won=win,stable=win,hit=win)
    data=[dict(options=dict(archive=option(a),later=option(b))) for a,b in
          [(False,True),(False,True),(True,False)]]
    r=fit.result(data,[True,False,True])
    assert r["used"]==2 and r["won"]["gain"]==r["won"]["loss"]==1


def test_aggregate_jitter_before_normalizing():
    x=score.metric([[10,2,0,0,0],[4,6,2,0,9]])
    assert x["n"]==14 and x["jerk"]==1800 and x["travel"]==.15
