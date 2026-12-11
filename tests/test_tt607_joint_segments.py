import numpy as np

from scripts.experimental.tt607_joint_segments import Stroke, Memory, feature, label
from scripts.experimental.tt609_segment_transfer import Flat


def test_temporal_control_same_predicted_displacement():
    y = label(np.vstack([np.full((2,6),.6),np.full((3,6),-.4)]))
    model = Memory(np.zeros((8,21)),np.tile(y,(8,1,1)))
    key = np.zeros(21)
    np.testing.assert_allclose(model.query(key),y)
    np.testing.assert_allclose(Flat(model).query(key),0.,atol=1e-13)
    q = np.zeros(6)
    x = np.array([.1,-1.,1.,0.,-3.,0.])
    assert len(feature(x,q,q,q))==21
    stroke = Stroke(model,True)
    args = (None,x,q,q,np.ones(6),np.full(6,-1.),np.full(6,1.),q,q)
    for size in [2,3]*4:
        for _ in range(size):
            np.testing.assert_allclose(stroke(*args),[.3 if size==2 else -.2]*5+[0.])
    assert [v["i"] for v in stroke.predictions]==[0,5,10,15]
    assert stroke(*args) is q


def test_requery_only_on_available_observations_at_boundary():
    y = np.full((6,2,5),.6)
    model = Memory(np.zeros((6,21)),y)
    stroke = Stroke(model,False)
    q = np.zeros(6)
    for i in range(6):
        x = None if not i else np.array([0.,-1.,.96,0.,-3.,0.])
        u = stroke(None,x,q,q,np.ones(6),-np.ones(6),np.full(6,.28),q,q)
        np.testing.assert_allclose(u,([0.]*6 if i<5 else [.28]*5+[0.]))
