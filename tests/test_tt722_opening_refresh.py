import numpy as np

from scripts.experimental import tt722_opening_refresh as T


def test_preserve_selected_phase_and_sign():
    for mode in (1, 2, 3):
        indices = [9, 8, 3]
        shift = T.C.U.probes()[indices[mode-1]]
        early, late = T.intervention(dict(combined=mode, indices=indices))
        np.testing.assert_array_equal(early, shift if mode != 1 else np.zeros_like(shift))
        np.testing.assert_array_equal(late, shift if mode != 2 else np.zeros_like(shift))
