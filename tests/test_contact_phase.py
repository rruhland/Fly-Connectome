import numpy as np
from scripts.continual import contact_phase as trial, contact_score as score


def test_public_speed_to_signed_time():
    x = trial.clocks(18.,-5.)
    np.testing.assert_allclose(x[:,0],18.)
    np.testing.assert_allclose(x.sum(0),36.)
    np.testing.assert_allclose(x[:,1],x[:,[0,2]].mean(1))
    np.testing.assert_allclose(x[1,2],18.+.13*60/4.4)
    assert 0<trial.clocks(10.,-.5)[0,2]<10.


def test_fixed_context_switch_and_hindsight_differ():
    y = np.zeros((4,2,3),bool)
    y[0,0,0] = y[1:,0,1] = True
    mask = np.array([True,False,False,True])
    indices = np.array([0,1,3])
    result = score.score(y,indices,0,mask,1)
    assert result==dict(wins=1,net=0,gained=[3],lost=[0])
    assert score.score(y,indices,0,mask,-1)['wins']==3


def test_replay_reproduces_all_learned_comparisons():
    out = score.report()
    assert out==trial.read(trial.ROOT/'results.json')
    assert out['scores']['rapid']['stand']['unchanged']['paired']['wins']==35
    assert out['scores']['other']['clamp']['unchanged']['paired']['wins']==69
