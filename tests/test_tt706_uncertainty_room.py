import numpy as np
from scripts.experimental import tt706_uncertainty_room as M


def test_match_needs_equal_nominal_label_and_close_cost():
    z = M.compare(np.array([True,False,False,False]),np.array([True,True,False,True]),
                  np.array([0.,-.3,.5,2.]))
    assert z["all"]["pairs"]==3 and z["all"]["concordance"]==2/3
    assert z["matched"]==dict(pairs=1,concordance=0.)


def test_group_informative_parents_and_check_upper_bound():
    rows = [dict(parent=i,matched=dict(pairs=i+1,concordance=1.)) for i in range(20)]
    assert not M.aggregate(rows,"matched")["room"]
    for i in range(2):
        rows[i]["matched"]["concordance"]=0.
    assert M.aggregate(rows,"matched")["room"]
    assert not M.aggregate(rows[:-1]+[rows[0]],"matched")["room"]
