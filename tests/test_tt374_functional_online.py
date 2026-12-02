
import numpy as np

from scripts.experimental.tt370_functional_guard import row_id
from scripts.experimental.tt374_functional_online import AGE_PAID, GuardStore


def row(x, tag, motion=-.3):
    key=np.full(16,x,float)
    return (key,np.full((21,6),motion,float),tag)


def bank():
    return [row(.5+j*.001,('live',j+1,1),j*.001) for j in range(768)]


def anchor(q,born=1):
    return dict(key=[0.]*16,tick=10,locked_rows=[row_id(q)],cutoff=.8,born_paid=born,
                ordered_goal_fingerprints=[['fixture',True]],used_source='credited')


def test_guard_refuses_crowding_and_keeps_the_exact_issued_slot():
    before=bank(); protected=anchor(before[0]); keeper=GuardStore(dict(reward=1,anchors=[protected]))
    near=[row(.01,('live',900,1))]
    a,receipt=keeper.admit(before,near,None)
    assert receipt['status']=='protected_slate_crowding'
    assert a is before and row_id(before[0]) in keeper.lock_ids()
    b,d=keeper.admit(before,[row(5.,('live',900,2))],None)
    assert d['status']=='admitted'
    assert len(b)==768 and row_id(before[0])==row_id(b[0])
    assert before[1][-1] not in {x[-1] for x in b}
    assert b[-1][-1]==('live',900,2)


def test_expired_guard_can_reopen_the_function_for_new_legitimately_earned_data():
    a=bank(); keeper=GuardStore(dict(reward=AGE_PAID,anchors=[anchor(a[0],1)]))
    b,d=keeper.admit(a,[row(.01,('live',900,1))],None)
    assert d['status']=='admitted' and b[-1][-1]==('live',900,1)
    assert not keeper.anchors


def test_new_near_duplicate_anchor_is_not_a_second_lock():
    bank0=bank(); keeper=GuardStore(dict(reward=1,anchors=[anchor(bank0[0])]))
    _,r=keeper.admit(bank0,[],anchor(bank0[10]))
    assert r['guard']=='near_existing_public_key'
    assert len(keeper.anchors)==1
