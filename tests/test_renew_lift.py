import numpy as np
import pytest

from scripts.continual import renew_lift as motor, renew_lift_score as audit


def observation(n,time,now,speed=1.5):
    return dict(effect=dict(n=n,request=dict(time=time+.5,incoming=-speed)),
                obs=dict(now=now),choice={'active':True})


def test_projection_renews_only_from_observed_crossings():
    c = audit.Clock()
    p = 1.5*60/9.81
    assert c.read(observation(1,.1,.2)) is None
    assert c.read(observation(2,.25,.2)) is None
    assert c.read(observation(2,.25,.25))==pytest.approx((p,p))
    # No new flight. Let the remaining time run out, with no automatic reset.
    assert c.read(observation(2,.25,.75))==pytest.approx((p-15,p))
    assert c.read(observation(3,.8,.76))==pytest.approx((1.2,p))
    assert c.read(observation(3,.8,.91))==pytest.approx((p-3.3,p))
    assert c.read(dict(choice=None)) is None


def test_clipping_near_absolute_origin_and_expiry():
    tape = np.tile(np.array([0.,30.,30.,30.,0.]),(12,1))
    w = np.full((2,motor.WIDTH),20.)
    w[1] *= -1
    o = tape[1,1:4]
    u = motor.apply(w,tape,3,o,np.ones(3)*.45,10,lambda i:(10.-i,7.))
    assert (u[:,:3]==tape[:3]).all() and (u[:,10:]==u[:,9:10]).all()
    assert (u[0,3,1:4]==34).all() and abs(u).max()<=34 and abs(u-tape).max()<=34
    assert abs(np.diff(u,axis=1)).max()<=8


def test_observed_speed_bounds_duration():
    assert motor.period(0)==3
    assert motor.period(4)==12
    assert motor.period(1.)==pytest.approx(60/9.81)
