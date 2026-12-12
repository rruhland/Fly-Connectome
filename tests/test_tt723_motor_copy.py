from unittest.mock import patch

import numpy as np

from scripts.experimental import tt723_motor_copy as T


def test_motor_copy_uses_clipped_reference_differences_after_control():
    def simple(s, delta, model):
        return s[:, :5]+.5*delta
    q = np.zeros(6)
    u = np.array([.8, -.8, 0., 0., 0., 0.])
    hi = np.full(6, .2)
    with patch.object(T.H, 'step', simple):
        offset, ref = T.corrected_body(q, q, q, u, q, q, q, -u, np.ones(6), -hi, hi, None)
        np.testing.assert_allclose(ref, [-.2, .2, 0., 0., 0., 0.])
        np.testing.assert_allclose(offset, ref[:5])
        offset, ref = T.corrected_body(q, q, q, u, q, q, q, u, np.ones(6), -hi, hi, None)
        np.testing.assert_array_equal(offset, np.zeros(5))
