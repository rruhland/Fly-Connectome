import numpy as np
from scripts.experimental import tt675_angle_practice as T


def test_width_preserving_angle_variation_leaves_original_and_time_unchanged():
    x = np.array([.2,-1.15,1.,.12,-3.9,.35])
    y = T.rotate(x,.75,True)
    t = (-1.53-x[1])/x[4]
    assert x[3]==.12 and y[3]==.87
    np.testing.assert_allclose(y[:3]+t*y[3:],x[:3]+t*x[3:])
    np.testing.assert_array_equal(T.rotate(x,.75,False)[:3],x[:3])
    np.testing.assert_allclose(T.rotate(y,-.75,True),x)
