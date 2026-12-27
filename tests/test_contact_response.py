"""CL1921. Check the information boundary and measured effects."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import contact_response as actor, contact_response_rates as model

ROOT = Path("artifacts/cl1921_contact_response")
OLD = ROOT.parent/"cl1916_recognize_motion"


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def test_no_current_or_future_writes_and_no_late_frames():
    film, = read(ROOT/"stress/active-0.json.gz")
    trace,views = film["trace"],film["detections"]
    a = actor.observe(trace,views)
    k = next(i for i,t in enumerate(trace) if t["obs"]["now"]==a.req.at)
    trace[k].pop("issued")
    trace[k+1:] = []
    b = actor.observe(trace,[v for v in views if v["gate"]["read"]<=a.req.at])
    assert a.views==b.views and a.req==b.req and a.reads==b.reads
    np.testing.assert_array_equal(a.u,b.u)
    np.testing.assert_array_equal(a.q,b.q)
    assert a.q.shape[0]==a.u.shape[0]+1 and a.req.index==len(a.u)-1
    old = read(ROOT/"stress.json.gz")["rows"][0]["rehearsal"]
    ready = np.array(old["state"][:24]).reshape(3,8)
    m = actor.Memory()
    assert m.predict(a,ready,.026)==m.predict(b,ready,.026)
    assert not m.errors and m.first is None


def test_movement_statistics_add_once_across_histories():
    a,b = actor.Fit(),actor.Fit()
    for i,m in enumerate((a,b)):
        record, = read(ROOT/f"stress/active-{i}.json.gz")
        m.learn(actor.observe(record["trace"],record["detections"],True))
    expected = actor.Fit()
    for i in range(2):
        record, = read(ROOT/f"stress/active-{i}.json.gz")
        expected.learn(actor.observe(record["trace"],record["detections"],True))
    combined = a.add(b)
    np.testing.assert_allclose(combined.face.response(),expected.face.response(),atol=1.e-10)
    np.testing.assert_allclose(combined.joint.mass,expected.joint.mass)
    np.testing.assert_allclose(combined.joint.drive,expected.joint.drive)


def test_guard_keeps_material_without_timely_measurement():
    r = dict(times=dict(adjusted=1.),at=.9,speeds=dict(carry=50.),incoming=1.4)
    assert not actor.decide("carry",r,.75)
    r["speeds"]["carry"] = 90.
    assert actor.decide("carry",r,.75)
    assert not actor.decide("carry",r,.68)
    r.update(incoming=.4)
    assert not actor.decide("carry",r,.75)
    r.update(at=1.)
    assert actor.decide("carry",r,.75) and actor.decide("carry",None,.75)


def test_projection_matches_held_limit_and_preserves_commands():
    f, = read(ROOT/"stress/active-1.json.gz")
    e = actor.observe(f["trace"],f["detections"])
    before = e.u.copy()
    future = model.extend(e,"coast",{},actor.motor.GENERIC)
    assert np.max(abs(np.diff(np.vstack((e.u[-1:],future)),axis=0)))<=8
    assert np.max(abs(future))<=34
    speed = actor.speed(e,e.req.original,actor.motor.GENERIC,actor.blade.RIGID)
    held = np.tile(e.u[-1],(5,1))
    assert speed==model.predict(e,e.req.original,actor.motor.GENERIC,actor.blade.RIGID,held)
    np.testing.assert_array_equal(e.u,before)


@pytest.mark.parametrize("name",["stress","results","continuation"])
def test_input_pins(name):
    artifact = read(ROOT/f"{name}.json.gz")
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in artifact["pins"].items())


def test_held_launches_and_unannounced_switches():
    data = read(ROOT/"stress.json.gz")
    assert data["holds"]==[191625,191626] and len(data["proofs"])==26
    profiles = [r["rehearsal"]["params"][128:131] for r in data["rows"]]
    assert len({tuple(p) for p in profiles})==4
    for start in range(0,24,6):
        a,b,c,d,e,f = profiles[start:start+6]
        assert a==b==c==f and d==e and c!=d
    scores = read(ROOT/"results.json.gz")
    assert len(scores["holds"])==8
    assert sum(r["usable"] for rows in scores["evidence"].values() for r in rows)==143


def test_verified_choice_and_known_rate_forecasts():
    results = read(ROOT/"continuation.json.gz")
    base = read(OLD/"history.json.gz")["paths"]
    for name,run in results["traces"].items():
        assert [t["j"] for t in run["policy"]]==[t["j"] for t in base[name]["paths"]["carry"]]
    for rows in results["evidence"].values():
        later = [r["error"] for r in rows if r["usable"] and r["i"]%6]
        assert len(later)==20
        assert np.mean([abs(r["policy"]) for r in later])<np.mean([abs(r["rigid"]) for r in later])
