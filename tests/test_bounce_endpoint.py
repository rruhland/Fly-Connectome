from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_body import UNIT
from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_endpoint import Endpoint


def motor(offset):
    model = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.tile(.01*np.eye(8),(8,1,1)),rhs=np.zeros((8,8)),
                            coefficient=lambda h:np.array([1.,.5,0.,0.,0.,0.]),
                            state=np.zeros((5,5)))
    model.command = lambda *_:np.full(5,offset*UNIT/.08)
    return Competitive(SimpleNamespace(model=model))


def test_score_only_acknowledged_query_at_its_own_endpoint():
    learner = Endpoint(motor(1),motor(0),SimpleNamespace(tick=0))
    zero = np.zeros(5)
    goal = np.full(5,4*UNIT)
    learner.observe(0,zero,zero)
    np.testing.assert_equal(learner.model.command(goal,zero,4),zero)
    assert learner.submitted==0
    learner.acknowledge(zero)
    goal[:] = -1
    learner.observe(2,zero,zero)
    assert learner.weight()==0 and learner.completed==0
    learner.acknowledge(zero)
    learner.observe(4,zero,zero)
    assert learner.completed==1 and 0<learner.weight()<1
    np.testing.assert_allclose(learner.summary()["mae_ticks"],[4,0])
    np.testing.assert_allclose(learner.model.command(zero,zero,2),learner.weight()*UNIT/.08)
    learner.acknowledge(zero)
    learner.reset()
    assert not learner.waiting and learner.proposal is None
    assert not learner.export().rhs.any()


def test_exclude_private_steps_stale_goals_and_faulty_feedback():
    learner = Endpoint(motor(1),motor(0),SimpleNamespace(tick=1))
    q = np.zeros(5)
    learner.observe(0,q,q)
    learner.model.command(q,q,4)
    learner.bus.tick = 2
    learner.model.command(q,q,-.5)
    learner.acknowledge(q)
    assert learner.submitted==0
    learner.observe(2,q,q)
    learner.model.command(q,q,2)
    learner.acknowledge(q)
    learner.observe(4,q,q,valid=np.zeros(5,bool))
    assert learner.submitted==1 and learner.completed==0 and learner.weight()==0


@pytest.mark.parametrize("mode",["goal","reverse"])
def test_velocity_error_affects_direction_and_sign_control(mode):
    learner = Endpoint(motor(1),motor(0),SimpleNamespace(tick=0),mode)
    q = np.zeros(5)
    learner.observe(0,q,q)
    learner.model.command(q,q-UNIT,2)
    learner.acknowledge(q)
    learner.observe(2,q,q)
    assert learner.strength<0
    assert bool(learner.weight()>0)==(mode=="reverse")
