import numpy as np
from scripts.continual import time_corridor as study


def test_time_can_remove_conflict_only_when_travel_allowed():
    boxes = np.array([[[0.],[.2]],[[.5],[.6]]])
    times = np.array([0,3])
    assert study.conflicts(boxes,times,.09)[0,1,0]
    assert not study.conflicts(boxes,times,.1).any()
    path = study.path(boxes,times,np.array([.1]),np.zeros(1),np.arange(4))
    np.testing.assert_allclose(path[:,0],[.2,.3,.4,.5])


def test_protect_existing_examples_then_maximize_rescues():
    bad = np.zeros((5,5),bool)
    for i,j in ((0,1),(2,3),(2,4)):
        bad[i,j]=bad[j,i]=True
    assert study.subset(bad,[0],[1,2,3,4])==[3,4]
