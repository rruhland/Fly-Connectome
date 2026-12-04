import numpy as np

from scripts.experimental.tt470_feedback_search import direct, features, SHAPE, MAX_RATE


def test_zero_and_farward_are_bit_identical():
    q=np.array([-.33,-1.,-1.2,.7,-.2,0.])
    aim=np.array([-.2,-1.1,-1.3,.7,-.3,0.])
    direction=np.array([.29,.22,-.31,0.,.23,0.])
    stride=np.full(6,.06);lo=np.full(6,-2.);hi=np.full(6,2.)
    ball=np.array([-.34,-.91,1.03,1.12,-4.28,.50])
    assert direct(np.zeros(SHAPE),ball,q,q,aim,direction,stride,lo,hi) is direction
    ball[4]=3.
    assert direct(np.ones(SHAPE),ball,q,q,aim,direction,stride,lo,hi) is direction
    assert direct(np.ones(SHAPE),None,q,None,aim,direction,stride,lo,hi) is direction


def test_feedback_changes_with_achieved_encoder_motion_and_respects_authority():
    q=np.array([-.33,-1.,-1.2,.7,-.2,0.])
    aim=q.copy()
    base=np.full(6,.12)
    stride=np.full(6,.06);lo=np.full(6,-2.);hi=np.full(6,2.)
    b=np.array([-.34,-.91,1.03,1.12,-4.28,.50])
    gains=np.zeros(SHAPE);gains[:,1]=.20
    u=direct(gains,b,q,q+.090,aim,base,stride,lo,hi)
    v=direct(gains,b,q,q-.090,aim,base,stride,lo,hi)
    assert np.all(u[:5]<base[:5]) and np.all(v[:5]>base[:5])
    w=direct(np.full(SHAPE,3.),b,q,q-.090,aim,base,stride,lo,hi)
    assert np.max(abs(w-base))<=MAX_RATE+1.e-12 and w[-1]==base[-1]
    p,gate=features(b,q,q,aim,base)
    assert p.shape==SHAPE and gate>0
