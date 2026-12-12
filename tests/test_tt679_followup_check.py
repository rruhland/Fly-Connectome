import numpy as np
from scripts.experimental import tt679_followup_check as T


def test_referee_labels_separate_from_isolated_predictions():
    rows = [dict(actual=v,grade=[0.,p,p*1.1],direct=[0.,False,0.])
            for v,p in [(True,True),(True,False),(False,False)]]
    a = T.labels(rows)
    assert a["paid"]==2 and a["hits"]==a["rejected"]==1
    assert a["balanced"]==.75 and a["replay_high"]==1 and not a["direct"]


def test_equal_distances_not_an_advantage():
    x = np.array([[1.,0.],[2.,1.]])
    a = T.cKDTree(x)
    assert T.compare(x,a,a)["closer"]==0
