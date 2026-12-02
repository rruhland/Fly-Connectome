from contextlib import closing

import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.experimental import tt253_native_bounce as native


def test_first_bounce_includes_the_original_physical_rejections():
    if native.kernel() is None:
        pytest.skip("Native compiler and MuJoCo library unavailable")
    with closing(native.wide.arena()) as arena:
        flight = arena.partner.flight
        limits = dict(half_width=arena.table_half_width, half_length=arena.table_half_length)
        # A descending near-side ball, an out-wide one, a wrong-half bounce and a net shot.
        spin = np.array([.1, -8., 9.])
        cases = [([.09, -.5, .99], [.3, -.1, -.8], True),
                 ([1.2, -.7, .99], [.1, -.3, -.6], False),
                 ([.1, .45, 1.0], [0., -.06, -.3], False),
                 ([.0, .11, .86], [0., -2., .05], False)]
        for pos, vel, returns_xy in cases:
            departure = np.array([pos, vel, spin])
            a = native.ORIGINAL(flight, departure, **limits)
            b = native.bounce(flight, departure, **limits)
            assert (a is not None) == (b is not None) == returns_xy
            if a is not None:
                assert a.tobytes() == b.tobytes()
