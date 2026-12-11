import numpy as np

from scripts.experimental import tt592_continuation_policy as p


def bank():
    x=[0.] * 8
    return {
        'choices': {'1': {'law': [[.14,.12,0.,-.09,0.],[.14,.12,0.,-.09,0.]]}},
        'effect_reference': {'center':[0.,2.,1.], 'precision':np.eye(3).tolist()},
        'prior': [
            {'arm':'zero','public':x,'u':.64,'contrast':0.,'legal':False},
            {'arm':'zero','public':x,'u':.64,'contrast':0.,'legal':False},
            {'arm':'1','public':x,'u':1.4,'contrast':.76,'legal':True},
            {'arm':'1','public':x,'u':1.1,'contrast':.46,'legal':True},
        ],
    }


def test_actual_failed_direction_changes_future_exploit_but_not_equal_ticket_probe():
    a=bank()
    x=np.zeros(8)
    virgin=p.Memory(a)
    actual=p.Memory(a,[{'arm':'1','public':x.tolist(),'u':0.,'legal':False}]*3)
    assert virgin.choose(x,False,.9)[0]=='1'
    assert actual.choose(x,False,.9)[0]=='zero'
    assert [virgin.choose(x,True,k)[0]for k in (.1,.8)] == [actual.choose(x,True,k)[0]for k in (.1,.8)]
    np.testing.assert_array_equal(virgin.model['1'],actual.model['1'])


def test_missing_public_offer_does_not_become_a_miss():
    a=p.Actor.__new__(p.Actor)
    a.sample={'seen_delivery':False}
    assert a.settled('arm_fault',2,1) is None
    a.sample={'seen_delivery':True}
    assert a.settled('timeout',None,1) is None


def test_same_current_public_receipt_credit_keeps_winners_and_separates_missing_camera():
    perfect=p.utility(True,None,0,None)
    assert perfect==1.
    assert p.utility(False,None,0,None)==0.
    assert p.utility(True,True,1,.8)>perfect
    assert p.utility(True,None,0,.8)>perfect
