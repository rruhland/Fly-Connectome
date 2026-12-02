from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt305_random_weak_slate as slate
from scripts.experimental import tt305_weak_choice_calibration as choose
from scripts.experimental import tt305_weak_slate_report as report


def test_signed_model_fits_an_observed_impulse_without_reward_labels():
    rows=[]
    for i in range(24):
        h=[float(i%7-3)/4., float(i%5-2)/4.]
        r=dict(context=h,incoming=[.45,-4.,.5],normal=[0.,-3.5,0.],tangent=[.4,0.,.7],release=i)
        truth=np.array([[1.8,.4,0.],[.3,0.,0.]])
        r['outgoing']=choose.guess(r,truth).tolist()
        rows.append(r)
    assert all(choose.split(r['release'])==choose.split(r['release']) for r in rows)
    q=choose.parameters(rows,'conditioned')
    b=choose.parameters(rows,'constant')
    e=lambda coeff:np.mean([np.linalg.norm(choose.guess(r,coeff)-r['outgoing']) for r in rows])
    assert q[0,1] > .30 and e(q) < e(b)*.40


def test_candidate_assignment_only_changes_one_nominally_comparable_plan():
    goals=[np.full((21,6),x) for x in (0.,.2,.4)]
    summary=np.r_[1.,.2,np.zeros(11)];keys=[a.tobytes() for a in goals]
    def fake(alt):
        entries={k:(summary,np.r_[.05,1.,[0.,2.+i*.5,0.],np.zeros(4)],1.) for i,k in enumerate(keys)}
        return SimpleNamespace(inside_uncertainty=False,uncertainty=lambda g,n:(np.array([0,0,2]),np.array([1.,1.2,1.3])),
                    variant='elastic',strong_tick=-999,search_tick=71,choice=None,current=[np.zeros(6)]*3,
                    opaque_token=127,assigned_alternative=alt,nominal_receipts=entries,controls=lambda z:z[:5],
                    weak={})
    a,b=fake(False),fake(True)
    rank=np.array([4,5,6]);nominal=np.ones(3)
    assert slate.Player.robust(a,goals,rank,nominal)==(4,0,1.)
    assert slate.Player.robust(b,goals,rank,nominal)==(5,0,1.2)
    assert slate.Player.robust(b,goals,rank,nominal)==(4,0,1.)
    assert a.choice['alternative']==b.choice['alternative']


def test_through_flight_never_becomes_zero_departure():
    through=dict(incoming_sha256='same',observation={'label':'optical_through_flight'})
    known=dict(incoming_sha256='same',observation={'label':'timed_deflection'})
    assert report.physical_effect(through, known) is None

