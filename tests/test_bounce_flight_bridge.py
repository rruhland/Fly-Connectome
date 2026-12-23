from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.flight_bridge_audit import masked, predict, summary
from scripts.continual.bounce_flight_bridge import FlightBridge
from scripts.continual.bounce_relay import Relay


CENTER = np.array([.2,.4,.85])


def flight(points,*,released=True):
    ray = FlightBridge()
    track = SimpleNamespace(released=released,rest=None)
    for stamp,z in points:
        point = CENTER+[0.,0.,z]
        ray.observe(track,CENTER,stamp,point,None,None,None)
        ray.capture(stamp,point)
    return ray


def test_held_or_isolated_ball_cannot_enable_a_flight():
    held = flight([(1.,.25),(1.05,.23)],released=False)
    assert held.read(1.15,True) is None
    single = flight([(1.05,.23)])
    assert single.read(1.15,True) is None
    assert not held.bridged and not single.bridged


def test_one_extra_read_never_enters_history_or_refreshes_expiry():
    ray = flight([(1.,.25),(1.05,.23)])
    before = [(t,p.copy()) for t,p in ray.samples]
    assert ray.read(1.15,False) is None
    result = ray.read(1.15,True)
    np.testing.assert_allclose(result,CENTER+[0.,0.,.23-.4*.10-4.905*.15*.10])
    assert ray.read(1.16,True) is None
    assert ray.read(1.19,True) is None
    assert ray.bridged==[(1.15,1.05,"coast")]
    assert ray.last==1.05 and len(ray.samples)==2
    for (t,p),(s,x) in zip(before,ray.samples):
        assert t==s
        np.testing.assert_array_equal(p,x)


def test_unknown_contact_does_not_supply_a_rebound():
    ray = flight([(1.,.19),(1.05,.14)])
    assert ray.read(1.15,True)[2]==CENTER[2]
    assert ray.bridged==[(1.15,1.05,"arrival")]
    assert ray.read(1.18,True) is None
    # A real reacquisition replaces all extrapolation with the new image.
    ray.capture(1.16,CENTER+[0.,0.,.025])
    np.testing.assert_allclose(ray.read(1.19,True),CENTER+[0.,0.,.025])
    assert len(ray.samples)==1
    ray.capture(1.21,CENTER+[0.,0.,.090])
    assert ray.read(1.23,True)[2]>CENTER[2]+.090


def test_limit_only_extrapolation_at_the_plane_and_preserve_wrist_fallback():
    ray = flight([(1.,.18),(1.05,.10)])
    ordinary = Relay()
    for t,p in ray.samples:
        ordinary.capture(t,p)
    assert ordinary.read(1.13,True)[2]<CENTER[2]
    assert ray.read(1.13,True)[2]==CENTER[2]
    assert ray.bridged==[(1.13,1.05,"plane")]
    assert ray.read(1.15,True) is None
    ray.pending = (1.14,CENTER+[0.,0.,.05],(.05,.05,.10))
    np.testing.assert_allclose(ray.read(1.15,True),CENTER+[0.,0.,.05])
    assert len(ray.used)==1 and len(ray.bridged)==1
    ray.capture(1.155,CENTER-[0.,0.,.012])
    np.testing.assert_allclose(ray.read(1.155,True),CENTER-[0.,0.,.012])


def test_reversal_resets_even_a_slow_incoming_fit():
    ray = flight([(1.,.04),(1.05,.03),(1.1,.04)])
    assert len(ray.samples)==1
    assert ray.read(1.14,True)[2]==pytest.approx(CENTER[2]+.04)


def test_masking_never_conditions_on_a_censored_or_late_point():
    rows = [dict(stamp=t,sampled=t+.03,point=(CENTER+[0.,0.,z]).tolist())
            for t,z in [(1.,.25),(1.05,.23),(1.10,.18),(1.15,.11)]]
    data = dict(active=1.03,center=CENTER,samples=rows)
    report = summary(list(masked(data,skip=True)))
    assert report["extra_vs_hold"]["n"]==1
    values = predict(rows,3,1,1.03,CENTER)
    assert values[0] is None and values[1] is not None
    rows[2]["point"][2] += .12
    rows[3]["point"][2] += .23
    assert predict(rows,3,1,1.03,CENTER)==values
    rows[1]["sampled"] = 1.16
    assert predict(rows,3,1,1.03,CENTER)[1] is None
