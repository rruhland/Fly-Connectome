import numpy as np
import pytest
from scripts.continual.feedback_forks import inject
from scripts.continual.feedback_forks_score import stats
from scripts.continual.return_memory_score import compare
from scripts.continual.recent_table import condition


def test_training_callback_excludes_other_inputs_and_guard_fails_closed():
    with pytest.raises(ValueError):
        inject('new simulator version')
    hook = inject('double* approaches) { double obs[15]; '
                  'double u = goals[(static_cast<size_t>(i)*frames+t)*6+j] - y;')
    assert 'policy(i,t,obs,reference,proposed)' in hook
    assert 'goals[' not in hook


def test_rescue_requires_one_policy_passing_all_three():
    rows = [dict(awards=[[0,0,0],[1,0,1],[1,1,0],[0,0,0],[0,0,0]],hit=[False]*5)]
    scores = stats(rows)
    assert scores['union']['saves']==1
    assert scores['union']['reliable']==0


def test_largest_gain_removed_per_launch():
    rows = [dict(game=i,leg=j,legal=[True,False],stable=[True,False])
            for i,j in [(0,0),(0,1),(14,0)]]
    summary = compare(rows,0,1)
    assert summary['delta']==3 and summary['without_best']==1 and summary['openings']==2


def test_conditions_cross_releases_and_physics():
    assert condition(0)[0]==condition(2)[0]!=condition(1)[0]
    assert condition(0)[1]==condition(1)[1]!=condition(2)[1]
    with pytest.raises(ValueError):
        condition(4)


def test_reward_differences_reverse_and_shrink_on_ties():
    from scripts.continual import paired_policy as credit
    z = credit.perturb(0,1)
    v = np.array([1.,-1.])
    w = credit.fit(z,v)
    assert np.linalg.norm(w)>0
    np.testing.assert_allclose(credit.fit(z,-v),-w)
    np.testing.assert_array_equal(credit.fit(z,np.zeros(2)),np.zeros(15))
    rate = np.arange(5)/6.
    np.testing.assert_array_equal(credit.correction(np.zeros(15),rate,np.ones(5)),rate)


def test_component_contrast_reports_both_rigs():
    from scripts.continual.component_exchange_score import contrast
    rows = [dict(full=dict(flights=x),omit=dict(flights=1)) for x in (1,3,0,1)]
    r = contrast(rows,'full','omit')
    assert r['rigs']==[2,-1] and r['without_best']==-1
