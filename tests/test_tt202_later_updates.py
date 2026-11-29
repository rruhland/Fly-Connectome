from copy import deepcopy

from scripts.experimental import tt202_later_updates as study


def test_actions_compare_at_normal_control_cadence_and_include_length_change():
    assert study.action_difference(dict(actions=[[0.],[.8]]),dict(actions=[[0.],[.8]])) is None
    assert study.action_difference(dict(actions=[[0.],[.8]]),dict(actions=[[0.],[.799999999]])) == 1
    assert study.action_difference(dict(actions=[[0.],[.8]]),dict(actions=[[0.]])) == 1


def test_same_goal_different_physical_return_is_not_same_input_rescue():
    o=dict(leg=3, far_contact=dict(step=2),near_bounce=dict(ball=[0.,-1.,1.]),
           near_contact=None,near_landed=False,target=[0.,-1.2,1.04,3.5])
    frozen=dict(placements=dict(delivered=[{},{},{},o]),events=[],actions=[[0.]]*8)
    active=deepcopy(frozen)
    active['placements']['delivered'][3]['near_landed']=True
    control,shift=study.paired_receives(frozen,active)
    assert len(control)==1 and not shift and control[0]['active'] and not control[0]['frozen']
    active['placements']['delivered'][3]['near_bounce']['ball'][2]+=.000001
    control,shift=study.paired_receives(frozen,active)
    assert control==[] and shift['identical_goal'] and shift['frozen']['returned']==False
