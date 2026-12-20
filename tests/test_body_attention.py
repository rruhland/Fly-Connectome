import numpy as np
from scripts.continual import body_attention as body, held_transfer as trial,held_transfer_score as score


def test_ridge_covers_constant_and_duplicate_state_columns():
    rng = np.random.default_rng(684)
    x = np.zeros((32,28))
    x[:,0] = 1
    x[:,1:8] = rng.normal(size=(32,7))
    y = rng.normal(size=(32,5))
    w = rng.random(32)
    observed = body.read(x,y,w)
    g = x.T@(w[:,None]*x)+np.diag([0.]+[.08]*27)
    np.testing.assert_allclose(g@observed,x.T@(w[:,None]*y),atol=1.e-12)
    np.testing.assert_array_equal(observed[8:],0.)


def test_selection_counts_ignore_award_locations():
    a = trial.masks([1,2,0,3],6830)
    b = trial.masks([0,0,0,6],6830)
    assert a['sample'].sum()==6
    np.testing.assert_array_equal(a['sample'],b['sample'])
    assert not np.array_equal(a['success'],b['success'])


def test_held_gate_requires_both_schedules_and_views():
    def passes(values):
        return score.compare(dict(a=values,b=[0]*4),'a','b')['passed']
    assert passes([1,1,0,0])
    assert not passes([1,0,0,1])
    assert not passes([0,1,0,1])
