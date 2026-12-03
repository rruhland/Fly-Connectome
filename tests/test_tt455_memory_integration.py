import numpy as np

from scripts.experimental import tt455_memory_integration as t


def test_guard_treats_a_winning_legal_shot_as_full_success_without_powered_answer():
    k=np.zeros(19)
    paid=dict(paid=True,powered=False,won_on_return=True)
    actual=dict(paid=True,powered=True,won_on_return=False)
    fault=dict(paid=False,powered=False,won_on_return=False)
    a=dict(id=7,mode=6,key=k.tolist(),base=fault,memory=paid)
    ordinary=dict(id=9,mode=6,key=k.tolist(),**paid)
    assert t.value(paid)==t.value(actual)==1.0
    without_veto=t.Guard(dict(ordinary=[],paired=[a],radius=.50))
    assert without_veto.decide(k,6)[0]
    with_veto=t.Guard(dict(ordinary=[ordinary],paired=[a],radius=.50))
    approved,v=with_veto.decide(k,6)
    assert not approved and v['old_action_legal_guard']
    enough=t.Guard(dict(ordinary=[ordinary],paired=[a,dict(a,id=11)],radius=.50))
    assert enough.decide(k,6)[0]


def test_actual_lost_legal_payment_is_not_relabelled_unreachable():
    k=np.zeros(19); good=dict(paid=True,powered=True); bad=dict(paid=False,powered=False)
    pair=[dict(id=42,mode=0,key=k.tolist(),base=good,memory=bad),
          dict(id=314,mode=0,key=(k+.05).tolist(),base=bad,memory=good)]
    model=t.Guard(dict(ordinary=[],paired=pair,radius=.6))
    assert not model.decide(k,0)[0]
