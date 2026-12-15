import numpy as np
from scripts.continual import wrist_odds as j


def test_odds_decomposition():
    table = np.array([[.1,.6,.3],[.2,.2,.6],[.2,.6,.2]])
    for y in (-1,0,1):
        kl,value,success,side = j.evidence(table,1,y)
        assert kl>0 and np.isclose(value,success+side)
        assert np.isclose(side,0.)
    assert j.evidence(table,2,0)[1]==0


def test_odds_records():
    a = j.report()
    b = j._read(j.ROOT/'results.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
