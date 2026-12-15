import numpy as np
from scripts.continual.first_motion import START, join
from scripts.continual.motion_carry import Memory, play


def test_switch_limited_and_causal():
    limits = np.array([[.05]*5,[-1.]*5,[1.]*5])
    u = np.zeros((32,5))
    u[:,4] = .2
    v = u.copy()
    v[:,4] = -.1
    np.testing.assert_array_equal(join(u,u,np.zeros(5),limits),u)
    s = join(u,v,np.zeros(5),limits)
    np.testing.assert_array_equal(s[:START],u[:START])
    np.testing.assert_array_equal(s[:,:4],u[:,:4])
    assert abs(s).max()<=.8
    np.testing.assert_allclose(s.sum(0),v.sum(0))


def test_missing_and_outcome_gate():
    m = Memory('faults')
    m.write(.75,True)
    assert m.start(True)==0
    m.write(.75,False)
    assert m.start(True)==1
    assert m.action(1,None)==1
    assert m.action(1,1.25)==2
    m.write(None,False)
    assert m.start(False)==1


def test_read_only_selected_prefix():
    y = np.zeros((3,3,3,3,3),bool)
    info = np.full((3,3,3),np.nan)
    info[0,1,0] = .75
    info[2,2,1] = 1.25
    info[0,0,2] = 1.
    p,_ = play(y,{'diverse':info},[1,2,3],'carry',[1,2,2],1)
    np.testing.assert_array_equal(p,[[0,1],[1,1],[1,2]])
