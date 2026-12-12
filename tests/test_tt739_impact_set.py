import numpy as np
from scripts.experimental import tt739_impact_set as S


def test_score_each_informative_parent_equally():
    i = np.array([0,0,0,1,1,2])
    y = np.array([1,1,0,1,0,1],bool)
    v = np.array([[1.,0.],[1.,0.],[0.,0.],[0.,0.],[1.,0.],[1.,0.]])
    assert S.summarize(i,y,v)==dict(roots=2,pairs=3,ranking=[.5,.5])


def test_held_outcomes_do_not_change_kernel_prediction():
    x = np.arange(35.).reshape(7,5)*.03
    train = np.arange(7)<5
    y = np.arange(7)%2==0
    np.testing.assert_array_equal(S.scores(train,~train,x,y),S.scores(train,~train,x,y^~train))
