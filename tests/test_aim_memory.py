import numpy as np
from scripts.continual import aim_memory_score as score


def test_feedback_only_on_executed_commands():
    prior = (np.zeros((1,3)),np.zeros((1,2,9),bool))
    x = np.zeros((3,3))
    y = np.zeros((3,2,9),bool)
    d = score.select('cold',prior,x,y)
    assert d['actions']==[0,1,0]
    changed = ~y
    changed[np.arange(3),d['actions'],4] = False
    assert score.select('cold',prior,x,changed)==d
    changed[0,0,4] = True
    again = score.select('cold',prior,x,changed)
    assert again['prob'][0]==d['prob'][0] and again['actions'][:2]==[0,0]


def test_transfer_with_no_nominal_opportunity():
    d = score._read(score.ROOT/'results.json')
    other = score.report()
    for x in (d,other):
        x.pop('analysis')
    assert d==other
    assert not d['advance'] and not d['room']
    assert d['roles']['carry']['reliable']['gained']==[11]
    assert d['opportunity']['legal']['gained']==[]
