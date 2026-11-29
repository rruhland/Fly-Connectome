import numpy as np

from scripts.experimental import tt131_precontact_pulse as t


def obs(y,vy=4.):
    return np.array([.05,y,1.10,-.13,vy,.52])


def test_clock_requires_observed_outbound_history_and_clean_rearm():
    c=t.Clock()
    assert c.update(12,obs(1.18),12*t.DT) is None
    assert c.update(2,obs(-.52),2*t.DT) is None
    assert c.update(14,obs(1.19),8*t.DT) is None
    assert c.update(14,obs(1.19),14*t.DT) is not None
    assert c.update(16,obs(1.22),16*t.DT) is None
    assert c.update(18,obs(1.26,-4.),18*t.DT) is None
    assert c.update(19,obs(1.22),19*t.DT) is None
    assert c.opportunities==1


def example(i, effect, height=1.00, answer=True):
    return dict(id=i,cue=t.cue(obs(1.19),np.zeros(6),np.zeros(6),.05).tolist(),stock=0,
                gain={'wrist':effect},height=height,actual={'wrist':{'answered':answer}})


def test_promotion_needs_two_real_independent_answered_gains():
    a=example(1,1); b=example(2,1,answer=False)
    assert t.qualified([a,a,b])==[]
    b['actual']['wrist']['answered']=True
    assert t.qualified([a,b])==['wrist']
    assert t.qualified([a,b,example(4,-1,height=1.08)])==[]
    assert t.Values([a,a]).choice(np.asarray(a['cue']))[0]=='stock'
    assert t.Values([a,b]).choice(np.asarray(a['cue']))[0]=='wrist'


def test_capped_before_receipt_is_not_a_failed_return():
    offer=dict(near_landed=False,near_bounce={'time':1.12},far_contact={'time':.95})
    row=dict(pulse=[dict(opportunity=0,tick=54)],placements={'delivered':[offer]},
             events=[{'kind':'legal_return','side':-1}])
    assert t.received(row,0,'stock')[1] is None
    row['events'].append({'kind':'point'})
    assert t.received(row,0,'stock')[1]==offer


class Eye:
    def __init__(self):
        self.latest=type('Estimate',(),{'time':0.})()


def test_issued_motor_option_clips_and_releases_at_first_inbound(monkeypatch):
    monkeypatch.setattr(t.season.Player,'step',lambda m,k,e,x,q,ref,base:base.copy())
    a=t.Player.__new__(t.Player)
    a.eyeclock=t.Clock()
    a.best=None
    a.selected=None
    a.mode='wrist'
    a.pulse=None
    a.proposed=[]
    a.limits=np.full(6,.088),np.full(6,-2.),np.full(6,2.)
    ref=np.zeros(6);home=np.zeros(6);e=Eye()
    a.step(0,e,obs(-.51),ref,ref,home)
    for k in range(2,7):
        e.latest.time=k*t.DT
        ref=a.step(k,e,obs(1.19),ref,ref,home)
        assert abs(ref[3])<=t.MAX_REF+1e-12
    assert abs(ref[3])>.10
    e.latest.time=7*t.DT
    assert np.array_equal(a.step(7,e,obs(1.20,-4.),ref,ref,home),home)
    assert a.pulse is None and a.proposed[0]['end']==7
