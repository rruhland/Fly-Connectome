import numpy as np
from scripts.experimental import tt682_preparation_warning as T


def test_early_features_read_only_current_and_previous_public_packets():
    h = [None]*13+[dict(q=np.ones(6)),dict(x=[0.,-.53,1.,-.2,-3.8,1.],q=np.zeros(6),ref=np.zeros(6))]
    a = T.features(h,0)
    np.testing.assert_array_equal(a,T.features(h+[dict(q=None,x=None)],0))


def test_lateral_ranking_returns_original_row_numbers():
    score = np.arange(8)
    hard = np.array([False]*7+[True])
    m = T.measure(score,hard,hard,np.array([False,False,False]+[True]*5))
    assert m["chosen"]==[7] and m["hard"]==1 and m["stock"]==1
