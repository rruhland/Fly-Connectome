import numpy as np
from scripts.continual import refine as j, refine_score as score


def test_teacher_ties_prefer_nominal_then_quality():
    win = np.array([[0,0,1],[1,0,0],[1,0,0],[0,1,1]],bool)
    cost = np.array([[-2],[2],[1],[4]])
    assert list(j.rank(win,cost))==[3,2,1,0]


def test_selection_before_interior_heights():
    r = score.report()
    assert r==j._read(j.ROOT/'results.json')
    assert r['panels']['all']['reliable']['counts']==[2,8,8]
    assert not r['advance'] and not r['adapted']
