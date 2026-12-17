import numpy as np
from scripts.continual import continuation as learner,continuation_score as score


def test_step_uses_signed_perturbation_and_empty_columns():
    seed = np.zeros(10)
    weights = learner.proposals(seed)
    q = np.stack((weights[:,:5]-weights[:,5:],weights[:,:5]),axis=1)
    q[:,:,1] = 0.
    target = np.zeros((2,5))
    target[:,:2] = .15
    target[1,3] = -.01
    v = learner.update(seed,q,target)
    assert 0.<v[0]<=2*learner.PROBE[0]
    assert v[1]==0. and v[8]<0.
    assert np.max(abs(v)/learner.PROBE)<=2.


def test_selection_excludes_intermediate_stages_and_hidden_stability():
    rounds = [dict(stage=0,legal=[True],error=[0.]),
        dict(stage=2,legal=[False,True,True],error=[.01,.11,.09],award=[[False]*3,[True]*3,[True,False,False]])]
    assert learner.select(rounds)==(1,2)


def test_gate_protects_prior_wins():
    a = dict(prior=dict(legal=4),low=dict(stable=6),all=dict(stable=8,median=.2))
    b = dict(prior=dict(legal=5),low=dict(stable=2),all=dict(stable=6,median=.3))
    assert score.assess(dict(direct=b,gradual=a))==dict(viable=False,curriculum=False)
    a['prior']['legal'] = 5
    assert score.assess(dict(direct=b,gradual=a))==dict(viable=True,curriculum=True)


def test_early_termination_does_not_manufacture_a_gradient():
    center = np.zeros(10)
    q = np.zeros((21,2,5))
    q[1,1,:] = np.nan
    q[11,1,0] = -.1
    v = learner.update(center,q,np.full((2,5),.05))
    np.testing.assert_array_equal(v,center)
    assert learner.errors(q,np.zeros((2,5)))[1]==99.
    q[0,0,1] = np.nan
    np.testing.assert_array_equal(learner.update(center,q,np.ones((2,5))),center)


def test_initial_motion_agrees_up_to_an_early_miss():
    row = dict(earlier=[.1]*5,hit=False)
    score.trial.baseline_check([[.1]*5,[None]*5],row)
    with np.testing.assert_raises(AssertionError):
        score.trial.baseline_check([[.1]*5,[None]*5],dict(row,hit=True))
