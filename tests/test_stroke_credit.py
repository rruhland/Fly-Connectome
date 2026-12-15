import numpy as np
from scripts.continual import stroke_credit as c,stroke_credit_score as s


def test_credit_same_stroke_ignores_order():
    m = c.Memory('online')
    key = np.zeros(10)
    m.write(key,9,0,False)
    m.write(key,8,1,True)
    assert m.select(key,[9,7,6,5,8])==4
    assert m.select(key,[8,7,6,5,9])==0
    assert m.select(key+100,[9,7,6,5,8])==0


def test_feedback_delay_and_unseen_awards():
    def row(launch,y):
        return dict(launch=launch,index=[0],states=[dict(q=[0.]*10,rank=list(range(5)),
            award=[[False]*3]+[[y]*3]*4)],forecast=[0.]*6,ids=list(range(5)))
    for alt in (True,False):
        r = s.replay([row(1,alt),row(1,alt),row(2,True)],[],0)
        assert [x['entries']['online']['rank'] for x in r]==[0,0,1]


def test_stroke_book():
    a = s.report()
    b = s._read(s.ROOT/'results.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
