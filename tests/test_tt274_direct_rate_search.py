import numpy as np

from scripts.experimental import tt274_direct_rate_search as study


def test_late_public_gate_protects_center_and_uses_no_private_phase():
    x = np.array([.30,-1.1,.93,.47,-3.8,1.1])
    s = study.cue(x,np.zeros(6))
    assert s is not None and s.shape==(11,)
    x[0] = 0.
    assert study.cue(x,np.zeros(6)) is None
    x[0],x[4] = .30,3.8
    assert study.cue(x,np.zeros(6)) is None


def test_direct_rate_does_not_exceed_stock_controls_or_change_gripper():
    prev = np.array([-.8,.8,.8,-.8,.8,.026])
    pose = np.zeros(6)
    x = np.array([.32,-1.05,.99,.46,-3.8,1.2])
    u = study.executed_rates(prev,np.full(5,1.25),4,x,pose,pose)
    assert len(u)==6 and np.max(abs(u[:5]))<=.8
    assert np.min(np.abs(u[:5]-prev[:5]))>1e-3
    assert u[5]==prev[5]


def test_actual_reward_beats_shaping_and_invisible_outcomes_are_not_guessed():
    def event(name,paid,answered,loss,ticks=6):
        return dict(label=name,theta=np.ones(5),issued_ticks=ticks,paid=paid,answered=answered,
                    echo=None if loss is None else {'loss':loss})
    a=event('unanswered',True,False,0.)
    b=event('answered',True,True,.2)
    c=event('looks good',False,False,.01)
    d=event('unknown',False,False,None)
    assert [x['label'] for x in study.replacement_design([a,b,c,d])] == ['answered','unanswered']
    assert [x['label'] for x in study.replacement_design([c,d])] == ['looks good']
    assert not study.replacement_design([d])
