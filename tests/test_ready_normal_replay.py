"""CL1488. Verify the physical replay record without simulator imports."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import ready_normal_replay as check


def test_receipts_and_awards():
    proof = json.loads((check.ROOT/"replay.json").read_text())
    assert all(check.digest(path)==digest for path,digest in proof["pins"].items())

    def canonical(value):
        return check.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

    ids = set()
    for i, (group, angle) in enumerate(zip(proof["groups"],check.PITCH,strict=True)):
        data = json.loads(gzip.decompress((check.ROOT/f"live-{i}.json.gz").read_bytes()))
        assert group["pitch"] == angle
        assert len(group["rows"]) == 4
        for r, x in zip(group["rows"], data["rows"], strict=True):
            assert r["id"] == x["id"] and r["id"] not in ids
            ids.add(r["id"])
            assert canonical(x["actions"]) == r["actions_sha256"]
            assert canonical(x["events"]) == r["events_sha256"]
            assert canonical([o[1] for o in x["obs"]]) == r["observations_sha256"]
            awards = [e for e in x["events"] if e["kind"]=="legal_return" and e["side"]==1]
            hits = [e for e in x["events"] if e["kind"]=="contact" and e["side"]==1]
            assert r["contacts"] == len(hits) == 1
            assert len(awards)-1 == r["paid"] == 1
            assert awards[0]["step"] < hits[0]["step"] < awards[-1]["step"] == r["steps"]
            assert r["error"] < 1.e-10
    assert len(ids)==16
    assert proof["totals"] == dict(steps=2079, marks=1901, events=200, paid=16, contacts=16)


def test_wrong_pitch_rejected():
    # A plausible normal with the opposite signed pitch should fail independently
    # even if the recorded local normal agrees with the compiled one.
    pitch = 4.25
    half = (np.pi/2-np.deg2rad(pitch))/2
    z = np.pi/8
    q = [np.cos(z)*np.cos(half), -np.sin(z)*np.sin(half),
         np.cos(z)*np.sin(half), np.sin(z)*np.cos(half)]
    blade = SimpleNamespace(quat=q, pos=[0,0,-.092])
    paddle = SimpleNamespace(inertia=[1.,2.,3.], iquat=[1.,0.,0.,0.])
    a = SimpleNamespace(model=SimpleNamespace(geom=lambda _:blade, body=lambda _:paddle))
    n = np.cos(np.deg2rad(pitch))/np.sqrt(2)
    settings = dict(normal=[n,n,np.sin(np.deg2rad(pitch))], inertia=paddle.inertia, inertia_quat=paddle.iquat)
    check.geometry(a,pitch,settings)
    with pytest.raises(AssertionError):
        check.geometry(a,-pitch,settings)
