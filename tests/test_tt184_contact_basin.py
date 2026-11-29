import copy

import numpy as np
import pytest

from scripts.experimental import tt184_basin_play as live
from scripts.experimental import tt184_patch_corridor as motor


def test_exactly_one_partner_goal_moves_inside_unchanged_ranges():
    card=dict(index=1,seed=57,reply_seed=49,profile='reach')
    law=live.law(dict(type='redraw',leg=2,target_delta=[.018,.014,.007,.052]))
    for k in range(5):
        old,typ=live.partner.draw(card,k,'random',None)
        got,new=law(card,k,'random',None)
        assert new==typ and (got!=old)==(k==2)
        assert all(lo<=f<=hi for f,(lo,hi) in zip(got,live.partner.PROFILES['reach']))


def test_tube_resampling_reacts_to_attained_motion_with_same_initial_command():
    class Drive:
        stride=np.full(5,.055)
        def next(self,S,U):
            w=S.copy()
            w[:,:5]+=.035*U+.012*S[:,5:10]
            w[:,5:10]=.60*S[:,5:10]+.60*U
            w[:,10:]+=.055*U
            return w
    class Frame:
        def frame(self,q,jac):
            return q[:3], np.array([[0.,0.,1.],[0.,1.,0.],[1.,0.,0.]]), np.eye(3,5), np.zeros((3,5))
    s=motor.Tracker.__new__(motor.Tracker)
    s.model=Drive()
    s.ik=Frame()
    s.eye=np.eye(5)
    x=np.array([.252,-.97,1.05,.0,-3.,-.25])
    y=np.r_[[.253,-.91,1.02,0.,0.],[.0,-.5,.06,0.,0.],[.238,-.80,1.0,0.,0.]]
    tube=motor.Corridor(.975,.3,-1.48,np.zeros(2),np.array([0.,.25]),
        np.array([[0.,.14,0.,1.,0.,0.,0.,-2.6,0.]]*2),np.array([[.26,-.92,1.03,0.,0.]]*2))
    program=s.locked(y,x,tube)
    before,_=s.controls(y,x,tube)
    assert np.array_equal(program[0],before)
    p=s.model.next(y[None],before[None])[0]
    z=motor.propagate(x,motor.DT)
    assert np.array_equal(program[1],s.controls(p,z,tube)[0])
    # Additional motion along two axes and a perturbed updated optical ray.
    p[0]+=.06
    p[1]+=.14
    p[6]+=1.0
    z[0]-=.04
    after,_=s.controls(p,z,tube)
    assert np.linalg.norm(after-program[1])>.02
    assert abs(after).max()<=.8


def test_comparison_refuses_changed_physical_bounce_and_penetration():
    old=dict(far_contact=[1],near_bounce=[2])
    case=dict(type='untouched')
    native=dict(far_contact=(1,),near_bounce=(2,))
    row=dict(clearance=dict(penetration_samples=0,samples=720), prefix_sha256='x',
             handoff=dict(pulse_tick=None), matched=native, offer=native, start=None)
    rows=[copy.deepcopy(row) for _ in range(3)]
    live.compare(rows,case,old)
    rows[2]['matched']['near_bounce']=[3]
    with pytest.raises(ValueError,match='near bounce'):
        live.compare(rows,case,old)
    rows[2]['clearance']['penetration_samples']=1
    with pytest.raises(ValueError,match='CAD'):
        live.compare(rows,case,old)
