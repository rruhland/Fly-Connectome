import numpy as np
from scripts.continual import shared_undo as study
from scripts.continual.flight_lessons_score import load


def test_same_frame_knowledge_and_later_label():
    x = np.array([[1.,-5.,0.],[-.5,1.,0.]])
    a = next(study.events(x))
    x[1] = 0
    b = next(study.events(x))
    assert [k for k,y in a]==[k for k,y in b]
    assert a==[((1,0,0,1),.5),((2,1,0,1),.2)]
    assert all(y==0 for k,y in b)


def test_shared_scores():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['rows']).items())
    assert d['matched']['context']==load(study.source.ROOT/'results.json',set())['mse']['learned']
