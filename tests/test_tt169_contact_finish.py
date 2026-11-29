import numpy as np

from scripts.experimental import tt169_contact_finish as m


def test_weak_nearward_impulse_can_be_detected_without_native_contact_or_reward():
    nominal=.30; onset=.14; c=np.array([.04,-1.54,.95]); before=np.array([.1,-3.5,-.20]); after=np.array([.55,-2.6,.65])
    records=[]; poses=[]
    for tick in range(11,25):
        time=tick*m.DT; dt=time-nominal
        y=c+dt*(before if dt<0 else after)+.5*dt*dt*m.GRAV
        records.append((time,y,None));poses.append((time,np.array([.04,-1.56,1.])))
    event=m.public_impulse(records,poses,onset)
    assert event is not None and abs(event['time']-nominal)<.012
    assert event['outgoing'][1]<0 and np.linalg.norm(after-event['outgoing'])<.26


def test_supported_optical_pair_is_needed_for_a_correction():
    def row(k,v,paid=False):return dict(kind=k,optical_effect={'outgoing':v},action=[.08,0,0,0,0],actual_paid=paid)
    v=[0.,3.3,2.5]
    rows=[row('press_minus',[0.,-1.1,2.6],True),row('press_plus',[0.,2.8,2.1],False)]
    assert m.choose_action(rows,v,3.)['chosen']=='press_plus'
    assert m.choose_action(rows[:1],v,3.) is None


def test_one_sided_actuation_does_not_invent_motion_beyond_limit():
    negative=np.eye(5);negative[:,1]=0
    positive=np.eye(5)
    response=np.stack((negative,positive))
    v=np.array([-.1,-.2,.12,0,0])
    assert np.array_equal(m.apply_response(v,response),[-.1,0.,.12,0.,0.])
