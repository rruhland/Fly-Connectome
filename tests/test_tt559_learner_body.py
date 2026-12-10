from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scripts.experimental import tt559_direct_transfer as F, tt559_learner_body as D


def test_no_extra_coaching_after_true_complete_play_or_legal_winner():
    assert D.satisfactory(dict(legal=True,won=True,powered=False,next_legal=None))
    assert D.satisfactory(dict(legal=True,won=False,powered=True,next_legal=True))
    assert not D.satisfactory(dict(legal=True,won=False,powered=True,next_legal=False))
    assert not D.satisfactory(None)


def test_added_body_feedback_requires_prior_material_own_motion_and_outward_observation():
    class Existing:
        def __init__(self,*a):
            self.prior=SimpleNamespace(age=-1)
            self.onsets=[]
            self.i=0
        def command(self,x,*a):
            self.prior.age=0 if x[4]<0 else -1
            if x[4]<0:self.onsets.append(dict(t=self.i,max_delta=.05))
            self.i+=1
            return np.zeros(6)
    class Simple:
        def __init__(self,rows):pass
        def gate(self,k):return np.ones(3)
        def residual(self,key,w):return np.full(5,.08)
    q=np.zeros(6);rails=(q,q,np.full(6,.086),np.full(6,-1.),np.full(6,1.))
    x=np.array([0.,-.7,.9,0.,-3.,0.]);o=x.copy();o[4]=2.
    with patch.object(F.F,'Player',Existing),patch.object(F.F,'Preference',Simple):
        model=F.Player("advanced",{"lessons":[]})
        assert np.array_equal(model.command(o,*rails),q)
        assert np.array_equal(model.command(x,*rails),q)
        assert not model.prior_own_changed_receive
        assert np.array_equal(model.command(o,*rails),q)
        assert model.prior_own_changed_receive
        assert np.allclose(model.command(x,*rails),[.08]*5+[0.])
