from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt208_single_stream as t


def test_signed_public_outcome_updates_only_future_mean_weights():
    a=t.Online(True);b=t.Online(False);cue=np.zeros(12)
    already=a.weights(direction=1,sign=-1).copy()
    first=a.update(cue,0.,.91,1,-1,8);second=b.update(cue,0.,.91,1,-1,8)
    assert first['prior']==[0,0,0] and first['gradient']!=second['gradient']
    assert np.any(a.weights()) and not np.array_equal(a.weights(direction=1,sign=-1),already)
    assert np.linalg.norm(a.alpha)<=t.MAX_COEF
    before=a.alpha.copy();a.update(cue,1.4,None,2,1,0)
    assert np.array_equal(a.alpha,before)


def test_a_robust_lease_permanently_ends_the_current_probe():
    a=SimpleNamespace(current=5,cued_at=-1,active=False,phase_latched=False,
                      notes=[dict(tick=5,p=[0.,-.6,1.],chosen=None)],cue=None)
    f=np.ones((5,14))*.5;zero=np.zeros(5);h=t.Limited([0]*6,a);theta=np.ones((5,14))*.2
    assert np.any(h.choose(theta,f,1.,zero,False));assert a.active and len(a.cue)==12
    a.current=6;assert np.array_equal(h.choose(theta,f,1.,zero,True),zero)
    a.current=7;assert np.array_equal(h.choose(theta,f,1.,zero,False),zero)
    assert not a.active and a.phase_latched
