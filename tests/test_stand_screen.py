import numpy as np
from scripts.continual.stand_screen import translate


def test_reference_frame_only_changes_position():
    path = np.arange(35,dtype=float).reshape(5,7)
    before = path.copy()
    delta = np.array([0.,-.13,-.06])
    result = translate(path,delta)
    np.testing.assert_array_equal(path,before)
    np.testing.assert_array_equal(result[:,[0,4,5,6]],path[:,[0,4,5,6]])
    np.testing.assert_allclose(result[:,1:4]+delta,path[:,1:4])
