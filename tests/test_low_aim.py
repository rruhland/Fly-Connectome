import numpy as np
from scripts.continual.low_aim import select,bins
from scripts.continual.low_aim_score import alternatives
from scripts.continual.low_recall import Recall,program


def test_aim_and_depth_share_bins_and_valid_set():
    pool = np.zeros((5,23))
    pool[:,0] = [.2,.2,.2,.25,.25]
    pool[:,21] = [.01,.1,.02,.02,.09]
    pool[:,22] = [1.,.2,0.,0.,.15]
    idx = select(pool,lambda p:p[0]!=.2 or p[22]>0.)
    np.testing.assert_array_equal(idx,[[0,1],[3,3]])
    np.testing.assert_array_equal(bins(pool[idx[:,0]]),bins(pool[idx[:,1]]))
    assert select(pool[:0],lambda _:True).shape==(0,2)


def test_horizontal_counterfactual():
    x = np.array([0.,1.,2.,3.,4.,-.3,-1.7,.9])
    v = alternatives(x,np.array([0.,1.,0.]))['azimuth'][0]
    np.testing.assert_allclose(np.linalg.norm(v),np.linalg.norm(x[2:5]))
    assert v[2]==x[4] and v[1]>0.


def test_only_selected_skill_updates():
    f = np.array([.24,.97,.19,1.,-4.,-.4])
    skills = [dict(feature=f+d) for d in (0.,.01,-.51)]
    m = Recall(skills)
    assert m.rank(f)==[0,1]
    m.observe(f,0,False)
    assert m.rank(f)==[1,0]
    m.observe(f,0,True)
    assert m.rank(f)==[0,1]
    assert m.rank(f+[0,.1,0,0,0,0])==[]


def test_motion_tracks_clock_and_limits():
    f = np.zeros(6)
    s = dict(cue=f,clock=22.,pose=np.zeros(5),rate=np.full(5,.03))
    limits = np.array([[.086]*5,[-1.]*5,[1.]*5])
    ref = np.zeros(5)
    original = program(s,f,ref,limits)
    new = program(s,f+[0,0,.08,0,0,0],ref,limits)
    assert abs(new).max()<=.8 and np.any(original!=new)
    np.testing.assert_array_equal(original,program(s,f+.3,ref,limits,False))
