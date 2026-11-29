import numpy as np

from scripts.experimental import tt156_risk_action as t


def test_clipping_reconstructs_genuine_stock_rate_limits():
    ref=np.array([.99,0.]); inc=np.array([.10,.20]);lo=-np.ones(2);hi=np.ones(2)
    u=t.executable(np.array([[1.,1.],[1.,-1.],[-1.,0.]]),ref,inc,lo,hi)
    assert np.allclose(u,[[.1,.8],[0.,-.8],[-.8,0.]])


def test_one_earned_alternative_has_real_different_first_control():
    p=t.Provider.__new__(t.Provider)
    ready=np.zeros(6)
    g=np.repeat(np.array([[.2,0.,0.,0.,0.,0.]]),21,axis=0)
    p.options=[(np.zeros((1,16)),g[None]) for _ in t.old.NAMES]
    options=p.alternatives(np.zeros(16),ready,ready[None],(np.full(6,.12),-np.ones(6),np.ones(6)))
    assert len(options)==6
    assert all(abs(o['issued_preview'][0][0]-.8)<.00001 for o in options.values())
    same=p.alternatives(np.zeros(16),ready,g,(np.full(6,.12),-np.ones(6),np.ones(6)))
    assert not same


def test_policy_updates_only_explicit_paid_and_failed_records():
    key=np.zeros(16).tolist()
    options={k:dict(distance=.8,early_rate_difference=.4) for k in ('a','b')}
    model=t.Policy([dict(key=key,option='a',paid=True),dict(key=key,option='b',paid=False)])
    assert model.choose(key,options)[0]=='a'


def test_matched_rescue_requires_precontact_and_same_real_first_delivery():
    offer=dict(leg=0,near_bounce={'time':.2},far_contact={'time':.1},target=[.1],
               near_contact={'time':.39},near_landed=True)
    a=dict(memory={'before':'same'},actions=[[0.]]*20+[[.2]],events=[],
           placements={'delivered':[offer,{'near_bounce':{'time':1.2},'far_contact':{'time':1.0}}]})
    b=dict(a,actions=[[0.]]*21,placements={'delivered':[dict(offer,near_landed=False)]})
    out=t.compare(a,b)
    assert out['rescue'] and out['actual_next_opponent_answer'] and out['fork']==20
    late=dict(b,placements={'delivered':[dict(offer,near_landed=False,near_contact={'time':.29})]})
    assert not t.compare(a,late)['rescue']
    mismatch=dict(b,placements={'delivered':[dict(offer,near_landed=False,near_bounce={'time':.24})]})
    assert not t.compare(a,mismatch)['rescue']
