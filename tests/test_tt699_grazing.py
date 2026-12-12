import numpy as np

from scripts.experimental import tt699_grazing as M


def test_misses_count_as_risky_even_without_contact_radius():
    fb = np.zeros((5,9))
    fb[1:,1] = 1.
    fb[:,8] = [0.,.05,.06,.07,.03]
    ok = np.array([False,True,False,True,True])
    y = np.column_stack([ok,ok,ok])
    z = M.describe(y,fb,np.array([.07,.03,.065,.055,.04]),ok)
    assert z["no_hit"]==1 and z["actual"]["faults"]==2
    assert z["actual"]["successes"]==1 and z["predicted"]["successes"]==0
    assert z["auc"]==1.
