import numpy as np
from scripts.continual import ready_recall as learner,ready_score as score


def test_recall_and_ablation():
    p = dict(packet=np.zeros(6),pose=True)
    b = dict(packet=np.ones(6))
    assert learner.choose([p,b],np.zeros(6)) is p
    assert learner.choose([p,b],np.zeros(6),True) is b


def test_separate_launch_results():
    assert score.report()==score._read(score.ROOT/'results.json')
