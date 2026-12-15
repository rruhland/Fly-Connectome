import numpy as np
from scripts.continual import reach_log as score


def test_prior_launch_only():
    shots = [dict(launch=i,entry=(np.ones(15),.5,-.6,False)) for i in [1,1,2,2]]
    log = list(score.sequence('linear',[],shots))
    assert [step['n'] for step in log]==[0,0,2,2]
    assert [step['drive'] for step in log]==[False,False,True,True]
    assert not any(step['drive'] for step in score.sequence('wins',[],shots))
    assert not any(step['drive'] for step in score.sequence('frozen',[],shots))


def test_recommendations():
    r = score._read(score.ROOT/'results.json')
    assert r.pop('cpu')>0 and score.report()==r
