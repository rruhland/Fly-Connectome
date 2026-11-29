import numpy as np

from scripts.experimental import tt162_causal_gap as m
from scripts.experimental import tt162_gap_policy as action


def test_public_phase_and_short_actuator_waveform():
    x=np.array([0.,-.74,.87,.2,-4.,1.1])
    assert m.admit(x) and m.horizon(x)==10
    x[5]=-.5
    assert not m.admit(x)
    assert [m.gains(t,10) for t in (0,10,11,12,13,14)]==[1.,1.,.75,.5,.25,0.]


def test_rate_change_stays_in_original_reference_limits():
    q=np.zeros(6);d=np.ones(6)*.1
    u=m.command(np.array([.2,-.4,1.,-1.,0.,.002]),q,d,-.3*np.ones(6),.3*np.ones(6))
    assert np.allclose(u,[.8,-.8,.8,-.8,0.,.02])


def test_contact_gap_has_physical_face_normal_and_radial_components():
    class Fake:
        def pose(self,q):return np.zeros(3),np.array([0.,1.,0.])
    center=action.geometric_gap(Fake(),np.zeros(5),[0.,.024,0.])
    rim=action.geometric_gap(Fake(),np.zeros(5),[.06,.024,0.])
    assert center[0]==0 and rim[0]>.02 and rim[2]==.06 and rim[3]==0


def test_causal_atlas_uses_opposite_realized_joint_states_not_goal_or_outcome():
    def row(axis):
        out=[]
        for i in range(4):
            for s in (-1,1):
                q=np.zeros(6);q[i]=s*.14
                center=q[:3]*.2
                out.append({'measured':dict(q=q.tolist(),center=center.tolist(),precontact=True,pv=[0.,-1.39,1.,0.,-3.,.55])})
        return dict(case={'id':axis},available=True,q=[0.]*6,rate=[0.]*6,reference=[0.]*6,span=12,pair_effects=out)
    r=row(1); data=m.examples([r]); assert data[0]['axis']==0
    assert (data[0]['measured_gap_change']==-data[0]['observed_position_change']).all()
    model=m.Atlas([r,row(2)]); W,_=model.at(m.feature(r))
    assert np.allclose(W[:4,:4],np.eye(4)*(2/2.12)) and (W[:,4]==0).all()
