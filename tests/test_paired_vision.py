import numpy as np
from scripts.continual import paired_vision as trial, paired_vision_score as audit
from scripts.continual import consequence_direction as model,consequence_direction_score as score


def test_variation_uses_only_before_forecast():
    u = np.zeros((8,5,5))
    u[2,:2] = .3
    u[1,2:] = .8
    u[7] = .8
    assert trial.branches(dict(key=[0,0,2/60],u=u))==(5,2)


def test_absent_departure_and_adjacent_optical_packets():
    a = [0.,-1.,1.,0.,3.,2.]
    assert not audit.outcomes({0:[a,None,a]})
    assert audit.departure([a,None,a,a])[0]==3
    assert audit.outcomes({1:[a,a]})[1]['height']>0


def test_leave_whole_launch_out_including_later_offers():
    ids = np.array([1,1,2,2,3,3])
    x = np.tile([1.,0.,0.],(6,1))
    y = np.array([1.,1.,0.,0.,1.,0.])
    actual = model.credit(ids,x,y)
    y[:2] = -1.
    changed = model.credit(ids,x,y)
    np.testing.assert_array_equal(actual[:2],changed[:2])
    assert not np.array_equal(actual[2:],changed[2:])
    assert actual[2]>0


def test_stable_rescues_must_include_later_games():
    awards = [[0,0,0]]*2+[[1,1,1]]+[[0,0,0]]*3
    row = dict(awards=awards,game=1,hit=[1]*6)
    assert not score.measures([row]*4)['gate']
    assert score.measures([row]*3+[dict(row,game=17)])['gate']
