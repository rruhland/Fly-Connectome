import numpy as np

from scripts.experimental import tt117_moving_receipt as t


def row(q, dq, tick=20):
    return dict(preparation=[dict(q=q,dq=dq,ref=q,tick=tick,y=-.41)],
                activated=[dict(choice=True,tick=10)])


def test_requires_actual_cophased_q_match_and_rate_separation():
    q=[.23,-1.746,-1.593,1.39,-1.10,-.10]
    still=row(q,[0.,0.,0.,0.,0.,0.])
    moving=row([.24,-1.745,-1.615,1.42,-1.12,-.10],[0.,0.,-1.42,0.,0.,0.])
    assert t.compare(dict(still=still,moving=moving))['eligible']
    moving['preparation'][0]['q'][2]=-1.523
    assert not t.compare(dict(still=still,moving=moving))['eligible']
    moving['preparation'][0]['q'][2]=-1.60
    moving['preparation'][0]['dq'][2]=-.30
    assert not t.compare(dict(still=still,moving=moving))['eligible']
    moving['preparation'][0]['dq'][2]=-1.65
    moving['preparation'][0]['tick']=23
    assert not t.compare(dict(still=still,moving=moving))['eligible']


def test_ordinary_fallback_is_ineligible_for_a_motion_rescue():
    q=[.23,-1.746,-1.593,1.39,-1.10,-.10]
    still=row(q,[0.,0.,0.,0.,0.,0.])
    moving=row(q,[0.,0.,-1.42,0.,0.,0.])
    moving['activated'][0]['choice']=False
    assert t.compare(dict(still=still,moving=moving))=={'eligible':False}


def test_declining_a_mode_keeps_the_ordinary_memory_and_target(monkeypatch):
    monkeypatch.setattr(t.base.Receiver,'step',lambda obj,tick,eye,x,q,ref,floor:floor)
    monkeypatch.setattr(t.school,'low',lambda _:1.09)
    a=t.Kinetic.__new__(t.Kinetic)
    a.mode='moving'
    a.force=False
    a.choice=None
    a.activated=[]
    a.ordinary_memory=object()
    a.moving_memory=object()
    base=np.arange(6.)
    x=np.array([.1,.65,1.18,.02,-3.7,-.05])
    assert a.step(20,None,x,base,base,base) is base
    assert not a.choice and a.memory is a.ordinary_memory
