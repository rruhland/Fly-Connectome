import numpy as np
import pytest

from scripts.experimental.tt271_precontact_clock import exact_crossings, earliest_clock


def test_native_crossing_and_scheduled_optical_latency_are_distinct():
    xyz = np.array([[0., .44, 1.], [0., .48, 1.], [0., .65, 1.]])
    crossings = exact_crossings(xyz, .10, .01)
    assert crossings[.45] == pytest.approx(.1025)
    assert .70 not in crossings
    assert earliest_clock(crossings[.45]) >= crossings[.45]
    assert earliest_clock(crossings[.64], 3.384) >= earliest_clock(crossings[.64])
