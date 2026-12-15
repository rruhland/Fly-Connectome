import numpy as np
from scripts.continual import prepare_score as score,prepare_credit as learner


def test_delay_and_chosen_award():
    x = [0.,0.,1.,0.,3.,.5]
    rows = [dict(packet=x,launch=l,index=[i],wait=dict(award=[False]*3),
                 ready=dict(award=[True]*3)) for i,l in enumerate([1,1,2])]
    assert [d['use'] for d in score.history(rows,[],'online')]==[False,False,True]
    for r in rows[:2]:
        r['ready']['award'] = [False]*3
    assert [d['use'] for d in score.history(rows,[],'online')]==[False,False,True]


def test_spatial_weighting():
    m = learner.Memory('online')
    x = [0.,0.,1.,0.,3.,.5]
    m.learn(x,1,True)
    assert m.predict(x)[1]==.75
    assert np.isclose(m.predict([4.,*x[1:]])[1],.5)


def test_replay():
    a = score.report()
    b = score._read(score.ROOT/'results.json')
    for d in (a,b):
        d.pop('score_cpu')
    assert a==b
