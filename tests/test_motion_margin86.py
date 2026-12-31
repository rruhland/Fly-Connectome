"""Mechanical checks. No actions are chosen from simulated observations."""
import json

import numpy as np
import pytest
from scipy.optimize import brentq

from scripts.continual import motion_margin86 as m
from scripts.continual.motion_margin86_stress import alternate, universal_floor
from scripts.continual.motion_margin86_flights import counts, overall


@pytest.mark.parametrize("n", (24,27,32,35,48))
def test_envelopes_and_common_period(n):
    length = m.horizon(n)
    assert length % 3 == 0 and length*4 % n == 0
    for limit,(rate,acc) in m.LIMITS.items():
        for centered in (True,False):
            raw = m.bank(n,limit,centered)[0]
            x = m.complete(raw,n)
            assert len(x) == 300 and (x[:,0] == 0).all()
            if not centered:
                assert np.all(x >= [-25,-34,-34]) and np.all(x <= 7)
            assert (abs(x) <= 34).all()
            assert (abs(np.diff(x,axis=1)) <= rate).all()
            assert (abs(np.diff(x,n=2,axis=1)) <= acc).all()
            np.testing.assert_array_equal(x[:, -length:], x[:, -length-m.span(n):-m.span(n)])


def test_robust_intervals_both_sides():
    n = 29
    x = np.cos(np.arange(2*m.horizon(n)*20)*.0305).reshape(2,-1)
    expected = np.stack([np.roll(x,-k,axis=1) for k in range(-5,7)]).min(0)
    np.testing.assert_array_equal(m.windows(x,n), expected.reshape(2,-1,n*5).min(1))
    with pytest.raises(ValueError):
        m.replay(np.full((1,30,3),-35.),"signed",30)


@pytest.mark.parametrize("arm",m.BODIES)
def test_reissue_prior_independent_samples(arm):
    with np.load("artifacts/cl2083_lift_budget/cycles.npz") as archive:
        u = archive["commands_8"]
        old = archive["rigid_8_"+arm]
    expected = np.delete(old,[4,20],axis=1).reshape(-1,12)
    trace = m.replay(u[None],arm,24,receipt=.01837)[0]
    np.testing.assert_allclose(trace[:,:4],expected[:,[1,2,3,7]],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(trace[:,5],expected[:,10],atol=1.e-12,rtol=0)


def test_periodic_metrics_and_archive():
    x = np.cos(np.arange(9) * (2*np.pi/9.))[None,:,None]
    v,_,_,normalized = m.cyclic_metrics(x)[0]
    assert v == pytest.approx(60*m.SCALE*np.sin(np.pi/9)/np.sqrt(2.))
    assert normalized == pytest.approx((60*np.sin(np.pi/9))**2)
    s = m.archive()["summary"]
    assert s["R7"]["peak_step"] == [10,10,9]
    assert s["R8"]["peak_change"] == [7,8,8]
    assert s["all"]["hi"] == [7,7,7]


def test_varying_flight_height_energy_condition():
    height = np.array([.020,.017,.031,.013])
    duration = np.array([.270,.240,.220,.280])
    dy = np.roll(height,-1)-height
    outward = .5*m.GRAVITY*duration+dy/duration
    arrival = np.roll(.5*m.GRAVITY*duration-dy/duration,1)
    assert np.linalg.norm(outward) == pytest.approx(np.linalg.norm(arrival))
    e = .68
    required = (outward-e*arrival)/(1+e)
    assert np.sqrt(np.mean(np.maximum(0.,required)**2)) >= universal_floor(outward.min()**2/(2*m.GRAVITY),e)
    assert universal_floor(.045,.75) == pytest.approx(.13423251225742136)
    assert not counts(np.zeros(160),1.3,.75).any()


def independent_vertical(h, first, incoming, e):
    """Use numerical bracketing, separate from the C++ quadratic root."""
    phase = first + .5

    def height(t):
        return np.interp(t%len(h), np.arange(len(h)+1),np.r_[h,h[0]])

    for hits in range(24):
        z = height(phase)
        v = (height(phase+.0001)-height(phase-.0001))*600/.0002
        if v <= .05:
            return hits
        up = (1+e)*v + e*incoming
        samples = np.arange(int(phase)+1,int(phase)+601)
        t = (samples-phase)/600.
        rise = up*t - .5*m.GRAVITY*t*t
        separation = rise + z - height(samples)
        k = np.flatnonzero(separation<=0)[0]
        if not ((rise[:k]>=.045) & (separation[:k]>=.045)).any():
            return hits

        def gap(dt):
            return z+up*dt-.5*m.GRAVITY*dt*dt-height(phase+dt*600)

        dt = brentq(gap,t[k-1],t[k])
        phase += dt*600
        incoming = m.GRAVITY*dt-up
    return 24


def test_numerical_ball_and_absent_retiming():
    raw = json.loads((m.ROOT/"full_screen.json").read_bytes())["best"]["brake_offset"]["smooth"]
    n, key = raw["n"], raw["id"]
    u = m.complete(m.bank(n,"brake",False)[0][key:key+1],n)
    l = m.horizon(n)
    test = np.concatenate([u,np.tile(u[:,-l:], (1,12,1))],axis=1)
    trace = m.replay(test,"coupled",l,"B")[0]
    h = trace[:,3]
    incoming = m.GRAVITY*n/240.
    reference = counts(h,incoming,.6)
    assert overall(reference)["robust"] == 24
    assert alternate(trace,n)["needed"] < .60
    for ix in range(0,len(h),29):
        for j, offset in enumerate((-.03,0.,.03)):
            assert reference[ix,j] == independent_vertical(h,ix,incoming+offset,.6)


def test_complete_exposure_gate():
    data = json.loads((m.ROOT/"full_stress.json").read_bytes())["finalists"]
    assert len(data) == 8 and not any(x["passes"] for x in data.values())
    for model in data.values():
        assert len(model["cases"]) == 21
        assert max(c["repeat_error"] for c in model["cases"].values()) < .00001
