import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import arc_credit as sensor


def test_arc_intersection_over_a_blurred_exposure():
    def frame(t):
        v = -1.7 if t<9 else .93
        dt = t-9
        h = 18.+v*dt-.004905*dt**2
        return sensor.Frame(t, h if t else 123., 0.)
    marks = [frame(t) for t in range(-160,161,32)]
    hit = sensor.arc(marks,0.,-200.,200.)
    assert hit["incident"]==pytest.approx(-1.7)
    assert hit["outgoing"]==pytest.approx(.93)
    assert hit["rise"]==pytest.approx(.93**2/.01962)
    assert hit["time"]==pytest.approx(9.)
    assert sensor.arc(marks[:6],0.,-200.,200.) is None


def test_relative_speed_and_inverse_impact():
    hit = dict(incident=-1.9,outgoing=1.3)
    for blade in (-.05, .08, .28):
        ratio = sensor.rebound(hit,blade)
        assert sensor.infer(hit,ratio)==pytest.approx(blade)
    assert sensor.rebound(hit,None) is None
    assert sensor.rebound(hit,-2.) is None
    assert sensor.infer(hit,None) is None


def test_lag_on_common_curved_motion():
    t = np.arange(-100,900,3.)
    z = np.sin(t/50.)*17.
    marks = [sensor.Frame(u,None,np.interp(u-72,t,z)+22.) for u in np.arange(0,820.,33.)]
    assert sensor.delay(marks,t,z)==72.
    assert sensor.delay([], t,z)==40.


def test_eligibility_and_no_implied_failure():
    hit = dict(rise=45.,face=.051,eligible=True)
    def evaluate(*items):
        return sensor.count(dict(segments=[hit, *items]),"face")
    assert evaluate(hit)==(1,"censored")
    assert evaluate(None,hit)==(0,"missing")
    assert evaluate(dict(hit,face=.05),hit)==(0,"slow")
    assert evaluate(dict(hit,eligible=False))==(0,"expired")
    assert evaluate(dict(hit,rise=44.99999))==(0,"short")


def test_only_measurements_and_stamps():
    d = [{"gate":{"verified":i>=5,"stamp":.03*i,"read":.03*i+.01},
          "ball":[22,20,10],"face":[30,55]} for i in range(9)]
    assert sensor.sight(d)[-1].ball==-40.
    d[-1]["gate"]["read"]=.20
    with pytest.raises(ValueError):
        sensor.sight(d)


def test_complete_pairs_and_scores():
    root = Path("artifacts/cl1861_arc_credit")
    d = json.loads(gzip.decompress((root/"results.json.gz").read_bytes()))
    items = [r for rows in d["groups"].values() for r in rows]
    assert len(items)==72
    assert sum(len(x) for x in items)==141
    for k,v in d["changes"]["combined"].items():
        assert v["total"]==69 and v["changes"]==19
        assert v["changes"]==v["right"]+v["tied"]+v["reversed"]
        for r in items:
            for row in r.values():
                assert sensor.count(row["record"],k)==(row["n"][k],row["reason"][k])
