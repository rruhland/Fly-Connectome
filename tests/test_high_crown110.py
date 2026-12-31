"""Public CL2110 command checks without any need for a native court."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import high_crown110 as motor


def signal(side=1., kind=0):
    return motor.Signal(3, 11, side, kind, .5, .08, .07, 1.12)


def test_pulse_locality_reflection_and_saturation():
    original = np.zeros((46,5))
    rates = np.full((2,5), .21)
    right = motor.pulse(original,signal(),rates)
    left = motor.pulse(original,signal(-1.),rates)
    assert np.all(right[3:11]>0.) and not np.any(right[:3]) and not np.any(right[11:])
    np.testing.assert_allclose(right[3:11],right[3:11][::-1])
    np.testing.assert_array_equal(left,right*[-1.,1.,1.,1.,-1.])
    np.testing.assert_array_equal(original,0.)
    assert motor.pulse(original,None,rates) is original
    assert motor.pulse(original,signal(kind=-1),rates) is original
    assert motor.pulse(original+.79,signal(),rates).max()==.8


def test_warning_prefix_and_latch(monkeypatch):
    calls=[]
    def warning(drive,k,packet):
        calls.append(k)
        return signal()
    monkeypatch.setattr(motor,"warning",warning)
    read=motor.Read(np.ones((2,5))*.1)
    drive=SimpleNamespace(tape=np.zeros((46,5)))
    packet=[.2,-1.18,1.2,0.,-2.,1.]
    read.observe(drive,0,None)
    read.observe(drive,1,[np.nan]*6)
    read.observe(drive,2,[.2,-1.15,1.2,0.,-2.,1.])
    assert calls==[]
    read.observe(drive,3,packet)
    changed=drive.tape.copy()
    for k in range(4,46):
        read.observe(drive,k,packet)
    assert calls==[3]
    np.testing.assert_array_equal(drive.tape,changed)


def test_no_movement_outside_held_forehand():
    class Base:
        def __init__(self,response):
            self.response=response
        def point(self):
            pass
        def cue(self,t,ref,f):
            self.branch=f
        def command(self,t,u):
            return u
    wrapper=motor.extend(Base)
    with pytest.raises(ValueError):
        wrapper("both",crown=np.zeros((2,5)))
    actor=wrapper("hold",crown=np.zeros((2,5)))
    actor.point()
    actor.cue(10,None,"high_front")
    assert actor.warning is not None
    for family in ("high_rear","high_rejoin","wait","wide"):
        actor.cue(20,None,family)
        original=np.ones(5)*.1
        assert actor.warning is None
        assert actor.command(20,original) is original


def test_saved_selection_reconstructed():
    from scripts.continual import high_crown110_fit as fit
    rates=motor.load(set())
    groups=json.loads(gzip.decompress(fit.FIT.read_bytes()))["fits"]
    for k,group in enumerate(groups):
        vectors=fit.vectors(k)
        np.testing.assert_array_equal(vectors,group["vectors"])
        legal=np.array(group["legal"])
        margin=np.array(group["margin"]).T
        top=fit.sort(legal.T[:,:,None],margin,vectors)[:12]
        keep=np.array([0,*[i for i in top if i]])
        np.testing.assert_array_equal(keep,group["keep"])
        wins=np.array(group["wins"])
        np.testing.assert_array_equal(wins[:,:,0],legal.T[keep])
        best=fit.sort(wins,margin[keep],vectors[keep])[0]
        assert best==group["selected"]
        assert np.all(wins[best,:,0]>=wins[0,:,0])
        np.testing.assert_array_equal(vectors[keep[best]],rates[k])


def test_geometric_bound_allows_sampled_centers():
    from scripts.continual import high_crown110_reach as reach
    body,shift,_=reach.sample.high.load(set())
    geom=reach.geometry(body,shift)
    rng=np.random.default_rng(2110)
    q=rng.uniform(-1.5,1.5,(256,5))
    poses=body.pose(q)
    n=poses[:,3:]
    center=poses[:,:3]+shift+.026*n
    assert np.max(reach.radius(center,*geom)) < 1.e-6


def test_retained_evidence_and_shift_accounting():
    from scripts.continual import high_crown110_score as score
    base, new = [json.loads(gzip.decompress(p.read_bytes()))["rows"] for p in score.audit.FILES.values()]
    practice = score.profile(base)["distinct"]
    transfer = score.profile(new)["all"]
    assert (practice["n"], practice["assessed"], practice["fired"]) == (75,74,28)
    assert practice["scores"]["learned"]["displaced"] == practice["scores"]["learned"]["lost_stable"] == 0
    assert practice["scores"]["learned"]["rescued"] == 6
    assert transfer["unique"] == transfer["n"] == 26
    assert transfer["scores"]["learned"]["nominal"] == transfer["scores"]["held"]["nominal"] == 20
    assert transfer["scores"]["learned"]["lost_stable"] == 1
    for r in [*base,*new]:
        if "learned" not in r["results"]:
            continue
        k = r["at"]
        results = r["results"]
        assert k < r["n"]
        for key in ("learned","reverse"):
            np.testing.assert_array_equal(results["held"]["tape"][:k],results[key]["tape"][:k])
            np.testing.assert_array_equal(results["held"]["q"][:k+1],results[key]["q"][:k+1])


def test_warning_no_teacher_or_future_packet():
    from scripts.continual import high_crown110_fit as fit
    models=fit.sample.high.load(set())
    rates=motor.load(set())
    rows=json.loads(gzip.decompress(fit.TRAIN.read_bytes()))["rows"]
    count=0
    for row in rows:
        tape, reader=fit.replay(row,models,rates)
        if reader.signal is None or reader.signal.kind < 0:
            continue
        prefix={key:row[key] for key in ("tape","ref","limits")}
        prefix["packet"]=row["packet"][:reader.at+1]
        early, short=fit.replay(prefix,models,rates)
        np.testing.assert_array_equal(tape,early)
        assert short.signal==reader.signal
        count+=1
    assert count==33
