import numpy as np

from scripts.experimental import tt595_every_receive as e


def prior():
    return dict(centers=[[0.]*8,[.5]*8],arms={'1':{'law':[[.1,.2,0.,-.1,0.]]*2},
                    '2':{'law':[[.13,-.05,0.,.07,-.08]]*2}},records=[],
                    public_effect_reference=dict(center=[0.,2.,1.],precision=np.eye(3).tolist()))


def test_streaming_real_fault_can_reduce_future_action_value():
    warm=e.Readout(prior())
    x=[0.]*8
    old=warm.estimate(x)[1][1,0]
    for i in range(3):
        warm.ingest(dict(arm='1',x=x,channel='legal',value=0.))
    assert warm.estimate(x)[1][1,0]<old
    assert warm.n[1,0]==3
    frozen=warm.clone(updates=False)
    h=frozen.stamp()
    frozen.ingest(dict(arm='1',x=x,channel='legal',value=1.))
    assert frozen.stamp()==h


def test_exact_full_dose_choice_not_interpolated_and_neutral_has_own_seat():
    warm=e.Readout(prior())
    x=np.zeros(8)
    np.testing.assert_array_equal(warm.shape['1'],prior()['arms']['1']['law'])
    assert warm.decision(x,True,.05)[0]=='zero'
    assert warm.decision(x,True,.4)[0]=='1'
    assert warm.decision(x,True,.98)[0]=='2'


def test_immediate_then_delayed_actual_counterpart_action_opens_learning_inside_point():
    a=e.Actor.__new__(e.Actor)
    a.book=e.Readout(prior())
    a.count=0;a.ordinal=0;a.waiting=False;a.active=None;a.awaiting=None
    a.next_exists=False;a.latest=None;a.ticket=[(False,0.)]*8
    a.t=10;a.point=0;a.blind=False;a.credit=[];a.visits=[]
    a.hear([1,-1,1])
    assert a.count==1 and a.credit==[]
    a.hear([-1,1])
    assert len(a.credit)==1 and a.credit[0]['channel']=='legal'
    assert a.book.n[0,0]==1 and a.credit[0]['value']==1.
    a.latest=[0.]*8
    a.ticket[a.ordinal]=(True,.45)
    a.hear([-1])
    assert a.active['arm']=='1'
    a.settle('arm_fault')
    assert [(i['arm'],i['channel'],i['value'],i['next_arm'])for i in a.credit]==[
        ('zero','legal',1.,None),('zero','next',0.,'1'),('1','legal',0.,None)]
    assert a.ordinal==2
