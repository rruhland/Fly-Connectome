import numpy as np

from scripts.experimental import tt426_achieved_history as t


def test_departure_missing_crossings_remain_masked():
    assert t.descriptor(dict(status='no_confirmed_outward')) is None
    state=t.descriptor(dict(status='observed_outward',crossings=[[4,.04,1.19],None],observed_forward_m=.36))
    assert state[-2:].tolist()==[1.,0.]
    assert state[2:5].tolist()==[0.,0.,0.]
    assert state[5]<0.


def test_selected_target_is_an_old_paid_described_flight():
    dim=len(t.CUE_SCALE)
    goals=np.array([[0.,0.,.1,.3,.2,0.,1.,1.],[0.,0.,0.,0.,0.,0.,1.,1.],
                    [0.,0.,.09,.32,.19,0.,1.,1.], [0.,0.,.07,.28,.18,0.,1.,1.]])
    m=dict(context=np.zeros((4,dim)),goal=goals,paid=np.array([False,True,True,False]),
           answered=np.array([False,True,False,False]),groups=np.arange(4),support=.30)
    i,pick,neutral,w,d=t.select(m,np.zeros(dim))
    assert m['paid'][i] and np.array_equal(pick,goals[i])
    assert not np.array_equal(neutral,pick)
    assert t.select(m,np.ones(dim)) is None


def test_policy_without_live_supported_goal_matches_tt423_exactly():
    m=dict(motor=np.zeros((len(t.PROJ_IDX),t.GOAL_COUNT,5)))
    p=t.Pupil(m,'test'); q=p.home.copy();q[2]+=.007
    b=t.history.Pupil()
    ref=q.copy(); lo=np.full(6,-5.); hi=-lo; stride=np.full(6,t.D.STRIDE)
    for x in (None,np.array([.03,-.9,1.1,.2,-3.2,.8]),None,np.array([.03,-.6,1.1,.2,3.2,.8])):
        got,_,_=p.command(x,q,ref,stride,lo,hi)
        expected,_,_=b.command(x,q,ref,stride,lo,hi)
        assert np.array_equal(got,expected)
    assert not p.selections
