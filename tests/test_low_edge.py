import numpy as np
from scripts.continual.low_edge import motion, design, LEAD


def test_limited_from_cue_only():
    limits = np.array([[.086]*5,[-1.9,-1.7,-1.69,-1.65,-2.7],[1.9,1.7,1.69,1.65,2.8]])
    u = motion([.17,.92,.28,.5,-4.,-.4],np.array([.1,-1.7,-1.5,1.2,-.8]),9,limits,design())
    assert u.shape==(256,LEAD+32,5)
    assert np.max(abs(u))<=.8
    assert not u[:,:LEAD-9].any()
    assert u[:,LEAD-9].any()
