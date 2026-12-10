import numpy as np

from scripts.experimental import tt558_physical_collection as C
from scripts.experimental import tt558_broader_direct as A


def settle(legal=True,powered=True,next_item=True,won=False):
    return dict(legal=legal,powered=powered,next_legal=next_item,won=won)


def test_actual_ceiling_only_and_unobserved_target_preserved():
    case=dict(force_full_audit=False)
    h=dict(cut={'x':1},original=settle(False,False,None),usable=True,graded=settle())
    assert C.escalation(case,h)==('half-outcome-at-credit-ceiling',False)
    h['graded']=settle(True,True,False)
    assert C.escalation(case,h)[1]
    h['original']=settle()
    assert not C.escalation(case,h)[1]
    assert C.escalation(dict(force_full_audit=True),h)[1]
    h['cut']=None
    assert C.escalation(dict(force_full_audit=True),h)==('no-verified-cut',False)


def test_actual_next_receive_breaks_tie_before_effort():
    row=dict(options={'half':dict(delta=1,actual=settle(next_item=False)),
                      'mentor':dict(delta=1,actual=settle())})
    # With next physical outcome available only the stronger actual next
    # return enters the equal-primary-impact effort selection.
    assert A.pick(row,{'mentor':dict(public_issued=[])})==('mentor',1)


def test_broader_gate_preserves_stock_with_one_release_or_competing_controls():
    def lesson(i,v,w,d):
        return dict(id=i,anchor=[d]*26,value=v,weight=w,samples=[])
    x=np.zeros(26)
    a=A.Balanced([lesson(1,1.,7.,0.)])
    assert a.gate(x) is None and a.diag[-1]['positive_releases']==1
    a=A.Balanced([lesson(1,1.,1.,0.),lesson(2,1.,1.,0.)])
    assert a.gate(x) is not None
    b=A.Balanced([lesson(1,1.,1.,0.),lesson(2,1.,1.,0.),lesson(3,0.,1.,0.)])
    assert b.gate(x) is None and b.diag[-1]['zero_weight']==1.
