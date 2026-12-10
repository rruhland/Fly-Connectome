from scripts.experimental import tt528_next_receipt as m


def test_only_already_received_eligible_and_next_actual_return_reserved_for_stock():
    a=m.Credit()
    assert not a.eligible()
    a.referee('legal_return',1,10)
    assert not a.eligible()  # initial feed gets no credit
    a.referee('legal_return',-1,25)
    r=a.begin(1,1,.10,29,{})
    assert a.referee('legal_return',1,60)
    assert a.active is r and r['closed'] is None and not a.eligible()
    a.referee('legal_return',-1,87)
    assert r['next_received'] and not a.eligible()
    a.referee('legal_return',1,120)
    assert r['closure']=='two_legal' and r['earned']==2 and r['closed']==120
    a.referee('legal_return',-1,141)
    assert a.eligible()


def test_legal_winner_has_full_credit_without_inventing_next_fault():
    a=m.Credit();a.referee('legal_return',-1,10)
    b=a.begin(1,0,.03,13,{})
    a.referee('legal_return',1,30);a.referee('point',None,48)
    assert b['current'] is True and b['next'] is None and not b['next_received']
    assert b['closure']=='winner_no_reply' and b['earned']==1


def test_actual_stock_reply_fault_differs_from_no_offer_and_timeout():
    for stop in ('point','timeout'):
        a=m.Credit();a.referee('legal_return',-1,10);w=a.begin(0,1,.12,13,{})
        a.referee('legal_return',1,30);a.referee('legal_return',-1,40);a.referee(stop,None,55)
        assert w['next_received']
        if stop=='point':assert w['next'] is False and w['earned']==1 and w['closure']=='stock_following_fault'
        else:assert w['next'] is None and w['earned'] is None and w['closure']=='censored'


def test_assignment_coin_is_deterministic_per_registered_actual_exposure():
    opts=[m.assigned(2,0,j) for j in range(1,81)]
    assert set(opts)=={0,1} and opts==[m.assigned(2,0,j) for j in range(1,81)]
    assert opts != [m.assigned(2,1,j) for j in range(1,81)]
