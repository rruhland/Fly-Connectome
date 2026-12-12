import numpy as np
from scripts.experimental import tt687_crossover as T


def test_partner_depends_only_on_current_optical_observation():
    def row(x):
        return dict(history=[None]*24+[dict(x=[x,-1.,.95,.1,-3.7,0.])])
    rows = [row(i) for i in [.10,.12,-.16,.15]]
    pairs = T.nearest(rows,[0,1],[2,3])
    assert [(a,b) for a,b,d in pairs]==[(0,3),(1,3)]
    assert pairs[0][2]>pairs[1][2]>0.


def test_repair_counts_exclude_cases_that_became_legal_anyway():
    r = T.comparison(np.array([[0,1,1],[1,1,0],[1,0,1]],bool))
    assert r==dict(legal=[2,2,2],gain=[0,1,1],loss=[0,1,1])
