import numpy as np
from scripts.experimental import tt553_relative_practice as R, tt553_preference_fit as F


def played(legal, powered, reply, won=False):
    return dict(legal=legal,powered=powered,next_legal=reply,won=won)


def test_actual_return_credit_compares_following_only_when_both_receive_one():
    a=played(True,True,False)
    b=played(True,True,True)
    assert R.compare(a,b)==.35
    assert R.compare(b,a)==-.35
    assert R.compare(played(False,False,None),played(True,False,None,True))==1
    assert R.compare(b,played(True,False,None,True))==0
    assert R.compare(played(True,False,None,True),b)==0
    assert R.compare(a,None) is None


def lesson(i,value,offset=0.):
    t=np.full(26,offset)
    return dict(id=i,value=value,anchor=t.tolist(),samples=[dict(feature=t.tolist(),delta=[.3]*5)]
                if value else [])


def test_public_preference_requires_two_helpful_parents_and_respects_zero_anchors():
    key=np.zeros(26)
    two=[lesson(1,1.),lesson(2,1.,offset=.04)]
    assert F.Preference(two[:1]).gate(key) is None
    assert F.Preference(two+[lesson(3,0.)]).gate(key) is None
    m=F.Preference(two+[lesson(3,0.,offset=2.4)])
    a=m.gate(key)
    assert a is not None
    issued=m.residual(key,a)
    assert np.all((issued>0)&(issued<.3))
