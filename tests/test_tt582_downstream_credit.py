from scripts.experimental import tt582_downstream_fit as F


def outcome(legal, replied=False, won=False):
    return dict(legal=legal,powered=replied,won_on_return=won,reward=float(legal))


def record(*o):
    return dict(unresolved=False,cap=False,outcomes=list(o))


def test_legal_winner_is_not_an_imaginary_future_failure():
    v=F.grade(record(outcome(True,won=True)))
    assert v['value']==1.
    assert v['current_win'] and not v['following_own_fault'] and v['real_next_offers']==0


def test_robust_target_discriminates_same_paid_current_by_future_actual_own_failure():
    stock=F.grade(record(outcome(True,True),outcome(False)))
    helpful=F.grade(record(outcome(True,True),outcome(True,True),outcome(True)))
    assert stock['current'] and helpful['current']
    assert stock['following_own_fault'] and helpful['next_paid']==2
    assert F.tvalue(stock,helpful)>0.
    assert F.tvalue(helpful,stock)<-F.tvalue(stock,helpful)


def test_unresolved_does_not_get_a_gifted_outcome():
    q=record(outcome(True,True))
    q['unresolved']=True
    assert F.grade(q) is None
