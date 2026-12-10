import numpy as np

from scripts.experimental import tt514_flight_margin as flight


def make_rows():
    rows = [dict(t=t, x=None) for t in range(12)]
    for t,y,z in [(2,-.2,1.13),(4,.2,1.15),(8,.7,flight.TABLE_TOP)]:
        rows[t]["x"] = [.1,y,z,0.,3.,0.]
    return rows


def test_two_observed_sides_of_net_and_visible_landing():
    rows = make_rows()
    assert np.isclose(flight.observed_margin(rows,0,8),1.14-flight.NET_TOP)
    rows[8]["x"] = None
    assert flight.observed_margin(rows,0,8) is None


def test_inward_motion_cannot_certify_outward_crossing():
    rows = make_rows()
    rows[2]["x"][4] = -3.
    assert flight.observed_margin(rows,0,8) is None
