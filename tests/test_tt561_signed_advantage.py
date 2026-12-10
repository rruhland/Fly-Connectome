"""Tiny mathematical checks, never an outcome substitute for physical course."""
import numpy as np
from scripts.experimental import tt561_signed_advantage as T


CASE=dict(id=1,leg=0,width='lateral',depth='deep')


def tape(pay=True,next_pay=True,cmd=.3,q=.02):
    g=dict(legal=pay,powered=pay,won=False,next_legal=next_pay)
    return dict(stock=g,grade=g,cut=dict(t=0,key=[0.]*26),bounded=False,same_physical=True,
           placements=dict(delivered=[dict(near_contact={'time':2./60.})]),
           actions=[[cmd]*5]*3,view=[dict(t=i,q=[q]*5,gate=None)for i in range(3)])


def test_actually_different_tie_is_zero_not_a_loss():
    s=T.compare(CASE,tape(),tape(cmd=.45,q=.06))
    assert s['value']==0. and s['kind']=='safe-active-tie' and s['material']


def test_true_next_physical_outcome_is_signed_in_both_directions():
    a=tape(next_pay=False);b=tape(next_pay=True,cmd=.45,q=.06)
    assert T.compare(CASE,a,b)['value']==.35
    assert T.compare(CASE,b,a)['value']==-.35


def test_without_encoder_change_no_value_supervision():
    a=tape(next_pay=False)
    b=tape(next_pay=True,cmd=.45)
    s=T.compare(CASE,a,b)
    assert s['exact'] and not s['material'] and s['value'] is None


def test_neutral_choices_do_not_count_as_negative_votes():
    x=np.zeros(26)
    c=T.Value([dict(key=x,value=0.),dict(key=x,value=0.),dict(key=x,value=1.)])
    d=T.Value([dict(key=x,value=-1.),dict(key=x,value=0.),dict(key=x,value=1.)])
    assert c.predict(x)[0]>0. and d.predict(x)[0]==0.
