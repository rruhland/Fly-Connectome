import numpy as np
from scripts.continual import upper_score as s


def test_guard_preserves_missing_and_displaced_cases():
    w = np.zeros((3,5,21))
    w[0,3:] = np.nan
    check = np.array([[np.nan]*3,[-.005,0,0],[.002,0,0]])
    item = s.summarize(w,check,np.array([11,13,17]),np.ones(3,bool))
    assert item['drive']==3 and item['speed']==2 and item['clear']==1
    assert item['failed']==[11,13] and item['indices']==[17]


def test_checked_candidates():
    out = s.report()
    assert s.read(s.ROOT/'results.json')==out
    assert out['groups']['earlier']['miss']['n']==16
