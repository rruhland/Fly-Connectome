"""CL2133. Response model, causal motor readout and native command reissue."""
from functools import lru_cache
import gzip
import json

import numpy as np
import pytest

from scripts.continual import long_rally133 as motor, long_rally133_fit as fit
from scripts.continual import long_rally133_feedback as feedback
from scripts.continual import long_rally133_timing as timing
from scripts.continual import long_rally133_response as dyn

ROOT = motor.ROOT


@lru_cache()
def read(path):
    with gzip.open(ROOT/path) as stream:
        return json.load(stream)


@lru_cache()
def skill():
    return fit.live.load(set()),feedback.load(set()),np.load(ROOT/"pilot.npz")["limits"]


def test_mirror_motion_and_key():
    f = np.array([.27,1.195,.54,-.31,-2.61,1.])
    q = np.array([.62,-.95,-.37,1.48,-.53])
    speed = np.arange(1.,6.)/20.
    prev = q-.005
    ref = q+.01
    sign = np.array([-1.,1.,1.,1.,-1.])
    step = np.ones(5)*5.2/60.
    a,s,i = motor.key(f,q,prev,ref,speed,step)
    b,t,j = motor.key(f*[-1.,1.,1.,-1.,1.,1.],
                      *(motor.wide.reflect(v,-1.) for v in (q,prev,ref)),sign*speed,step)
    assert i==j==1 and s==-t
    np.testing.assert_allclose(a,b,atol=1.e-12)
    rule = motor.load(set())[i]
    z,_ = rule.read(a,s)
    z2,_ = rule.read(a,t)
    np.testing.assert_allclose(motor.wide.reflect(z[:5],-1.),z2[:5])
    np.testing.assert_allclose(z[5:10]*sign,z2[5:10])


def test_compiled_practice_reproduces_python_prediction():
    w = np.array(json.loads(dyn.FIT.read_bytes())["weights"])
    model = np.load(ROOT/"pilot.npz")
    x = model["k0"]
    t = x[:,2]*60.+model["delivered0"][:,10]
    # Pick a nonsaturated reference path, away from joint limits.
    step,lo,hi = model["limits"]
    for j in np.flatnonzero((t>14.) & (t<32.) & (model["cdelivered0"]<5.)):
        s,z = x[j],model["delivered0"][j]
        f = s[:6].copy()
        f[2] += motor.K/60.
        u = motor.rates(z,f,s[16:21],s[21:]/step,model["limits"])
        if np.max(abs(u))<.8 and np.all(s[16:21]>=lo) and np.all(s[16:21]<=hi):
            break
    else:
        raise AssertionError("missing unsaturated example")
    compiled = fit.engine(w,model["limits"])(s[None,:],z[None,:])[0]
    q,dq,ref = s[6:11],s[11:16],s[16:21]
    history = [q]
    n = int(t[j])
    for rate in u[:n+2]:
        target = np.clip(ref+step*rate,lo,hi)
        h = dyn.factors(q[None,:],dq[None,:])
        dq = np.array([dyn.prediction(b,h,target[i]-q[i],ref[i]-q[i])[0]
                       for i,b in enumerate(w)])
        ref,q = target,q+dq
        history.append(q)
    np.testing.assert_allclose(compiled[:20],np.array(history[-4:]).ravel(),atol=2.e-10,rtol=0.)


@pytest.mark.parametrize("active",[False,True])
def test_late_observations_unavailable_after_commit(active):
    prior,models,limits = skill()
    row = next(r for r in read("ascent-pilot.json.gz")["rows"]
               if timing.support(r["options"]["fresh"]["info"]) is active)
    p = row["public"]
    requested = timing.Player(models,prior,limits,p["f"],p["prev"],p["last"])
    archive = row["options"]["old"]
    branch = row["options"]["fresh"] if active else archive
    ref = np.asarray(p["ref"])
    for k,q in enumerate(branch["q"]):
        # Deliberately invalid packet beyond the decision must never be read.
        x = row["track"][k] if k<=row["start"] else object()
        u = requested.step(x,q,ref,archive["tape"][k])
        if k<row["start"]:
            assert requested.use is None
        else:
            assert requested.use is active
        np.testing.assert_allclose(u,branch["tape"][k],rtol=0.,atol=1.e-8)
        assert max(abs(np.asarray(u)))<=.8
        ref = np.clip(ref+limits[0]*u,*limits[1:])


def test_missing_packet_does_not_invent_bounce():
    prior,_,_ = skill()
    sight = feedback.Rising(prior,[.12,1.,.45,.1,-3.,.1])
    for _ in range(18):
        assert sight.step(None,np.zeros(5)) is None
    assert not sight.fall and sight.rise is None


@pytest.mark.parametrize("delay,span,use",[(.48,11.,True),(.52,11.,False),(.32,6.99,False)])
def test_timing_support_needs_agreement_and_time(delay,span,use):
    info = dict(k=12,fresh=[.2,1.,.35],first=[.2,1.,.35+delay/60.],
                code=[0.]*10+[span+12.-.35*60.])
    assert timing.support(info) is use


def test_split_and_reissued_grades_are_matched():
    train = {r["key"] for r in read("practice.json.gz")["rows"]}
    first = {r["key"] for r in read("pilot-pilot.json.gz")["rows"]}
    dev = read("development.json.gz")
    keys = [s["key"] for s in dev["rows"]+dev["quiet"]]
    assert len(keys)==len(set(keys)) and not set(keys)&(first|train)
    assert not first&train and (len(train),len(first))==(778,286)
    for row in dev["rows"]:
        old,new = [row["options"][k] for k in ("old","fresh")]
        assert row["won"]==old["grades"][0]["win"]
        assert row["hit"]==old["grades"][0]["hit"]
        assert row["reissued"]==len(new["q"])>row["start"]
        assert new["tape"][:row["start"]]==old["tape"][:row["start"]]
        assert new["q"][:row["start"]+1]==old["q"][:row["start"]+1]
        assert new["clearance"]["samples"]>1
