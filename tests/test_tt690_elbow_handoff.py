import numpy as np
from scripts.experimental import tt690_elbow_handoff as T


def test_ramp_changes_only_elbow_and_last_five_controls():
    stride = np.full(6,.1)
    h = [dict(ref=np.full(6,.01*i)) for i in range(25)]
    for goal,expected in ((.1,.1),(2.,.59),(None,.24)):
        controller = T.control(h,goal,stride)
        ref = h[14]["ref"].copy()
        for i in range(10):
            u = controller(i,None,None,None,ref)
            assert abs(u).max()<=.8
            np.testing.assert_allclose(np.delete(u,T.AXIS),.1)
            if i<5:
                np.testing.assert_allclose(u,.1)
            ref += u*stride
        np.testing.assert_allclose(ref[T.AXIS],expected)
