import numpy as np

from scripts.experimental import tt439_branchless_revision as t


def test_delay_and_single_chosen_action_until_answer():
    book=t.Ledger()
    m=t.Credit(book,True); key=np.zeros(12)
    m.event(3,1)  # eligible original serve, not this receive's return
    assert m.open(4,key,2,{})
    assert not m.open(6,key,4,{})
    m.event(7,-1)
    assert not book.actual
    m.event(23,1)
    assert not book.actual
    m.observe(24,np.zeros(6),.1,1)
    m.event(33,-1)
    assert len(book.actual)==1 and book.actual[0]['powered']
    assert book.actual[0]['option']==2
    assert m.open(37,key,4,{})
    m.end(49)
    assert len(book.actual)==2 and not book.actual[1]['legal']


def test_no_actual_feed_is_not_negative_training():
    book=t.Ledger();r=t.Credit(book,True)
    assert r.open(4,np.zeros(12),2,{})
    r.end(55)
    assert not book.actual
    assert r.finished[0]['credited'] is False


def test_compatible_evidence_can_direct_choice_but_awards_are_frozen_when_requested():
    key=np.zeros(12)
    old=[dict(key=key.tolist(),option=2,legal=True,powered=True,flight=.9),
         dict(key=key.tolist(),option=0,legal=False,powered=False,flight=.2)]
    store=t.Ledger(old)
    a,_=store.choose(key,np.ones(len(t.NAMES),bool),np.random.default_rng(4),False)
    no_support,_=store.choose(key+10.,np.ones(len(t.NAMES),bool),np.random.default_rng(4),False)
    assert a==2 and no_support==0
    c=t.Credit(store,False)
    c.event(7,-1);c.open(10,key,2,{});c.event(37,1);c.end(51)
    assert not store.actual


def test_optical_value_does_not_make_absence_a_fabricated_departure():
    assert t.flight_value(dict(status='no_confirmed_outward')) is None
    v=t.flight_value(dict(status='observed_outward',clock=4,crossings=[None,None],observed_forward_m=.25))
    assert 0.<v<.4
