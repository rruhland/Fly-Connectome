import numpy as np
from scripts.continual import group_transfer as trial, group_transfer_score as review


def test_profiles_withhold_exactly_one_combination_per_stream():
    for i in range(4):
        a,c,b,d,e = trial.profiles(i)
        assert all(np.all(t!=1) for t in (a,c,d,e))
        assert np.all(b==1) and np.allclose(a+c,2) and np.allclose(d+e,2)
        assert tuple(np.where(d==a)[0])==trial.FIRST[i]
        assert tuple(np.where(e==c)[0])==trial.FIRST[i]
        assert not any(np.array_equal(e,k) for k in (a,c,b,d))
        assert np.allclose(np.abs(e-1),[.27,.32,.29,.33,.31])
        for j in range(4):
            seen,new = trial.settings(i,j)
            np.testing.assert_array_equal(seen,(a,c)[(i+j)%2])
            np.testing.assert_array_equal(new,e)


def test_perfect_response_evidence_uses_no_group_hint():
    # Use noiseless evidence on the nearest grid points. Change joint order
    # after practice and require the inferred blocks to follow it.
    for i in range(4):
        for order in (np.arange(5),np.arange(5)[::-1]):
            x = np.array(trial.profiles(i)[:4])[:,order]
            bank = np.exp(-((trial.job.GRID[None,:,None]-x[:,None,:])/.02)**2)
            bank /= bank.sum(axis=1,keepdims=True)
            groups,_ = trial.memory.infer(bank)
            target = np.isin(order,trial.FIRST[i])
            assert sorted(groups)==sorted(tuple(np.where(target==v)[0]) for v in (False,True))


def test_scoring_fails_single_launch_and_second_half_reversal():
    def score(wins,losses):
        rows = []
        for i in range(24):
            for novel in (True,False):
                y = [novel and i in losses]*len(trial.ROLES)
                y[5] = novel and i in wins
                err = np.ones((len(y),4))
                err[5] = .5
                rows.append(dict(slot=i%4,game=i,id=i,novel=novel,legal=y,errors=err))
        return review.score(rows)['passed']
    assert score([0,13],[])
    assert not score([0],[])
    assert not score([1,2,3],[16])
