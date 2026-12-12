import numpy as np

from scripts.experimental import tt642_switch_bound as T


def test_decoded_lag_and_time_match_original_units():
    k = T.E.T.J.key([.11,-1.15,.85,.1,-4.,.8],np.zeros(6),[0.,.03,0.,-.04,0.,0.],np.zeros(6))
    np.testing.assert_allclose(T.features(k),[.1,.05])


def test_switch_bound_counts_changed_positives_and_protects_largest_group():
    ok = np.array([[False,True]]*8+[[True,False]]*2)
    large = np.arange(10)<8
    a = T.bounds(ok,np.zeros(10,dtype=int),large)
    assert a["unrestricted"]==a["constrained"]==6 and a["feasible"]>0
    b = T.bounds(ok,np.zeros(10,dtype=int),~large)
    assert b["unrestricted"]==6 and b["constrained"]==0 and b["feasible"]==0
