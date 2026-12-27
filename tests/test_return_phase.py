"""Offline safeguards for the CL1874 warning and diagnostic grades."""
from hashlib import sha256
import gzip
import inspect
import json

import numpy as np

from scripts.continual import return_phase as x


def test_public_clock_and_frozen_reader():
    body = inspect.getsource(x.public)+inspect.getsource(x.forecasts)
    assert sha256(body.encode()).hexdigest() == "9fd39ade5330544376ff196ca11a6c7adf2461950fb3073e57d81c234f4c715f"
    q = x.public(21, .5, 8, {"time": 40/30}, {"y": .05, "vy": .15})
    assert q["delay"] == 0 and q["cycle"] == 25
    np.testing.assert_allclose([q["drift"][k] for k in ("forward", "still", "reverse")], [70,50,30])
    assert x.public(21,.5,8,None,None)["drift"] == {}


def test_first_revision_only():
    def frame(i, n):
        return dict(i=i, effect=dict(n=n, cue=None, request={"time": 1.3}),
                    discovery=dict(phase=.5, period=8), obs={"shaft": None})
    forecast = x.forecasts([frame(16,1),frame(20,2),frame(21,2)])
    assert forecast["revision"]["read"] == 20
    assert forecast["entry"]["due"] is None


def test_absence_and_low_speed_are_distinct():
    c = dict(time=1., speed=.05, rise=.045)
    assert x.grade(c, None) == "speed"
    assert x.grade(c, None, powered=False) == "pass"
    assert x.grade(c, 1.) == "expired"
    assert x.grade(c, None, .05) == "both"
    assert x.grade(None, None) == "absent"


def test_orthogonal_energy_components():
    v = np.array([[0,2,2,2,0], [1,2,0,-2,3]])
    np.testing.assert_allclose(x.components(v), [[12,0,0], [0,8,10]])


def test_reproduce_warning_counts_and_paired_controls():
    data = json.loads(gzip.decompress((x.ROOT/"results.json.gz").read_bytes()))
    for panel, expected in zip(data.values(), [(47,10,2,7,3),(14,4,1,2,1)], strict=True):
        stats = x.report(panel["rows"])
        assert stats == panel["summary"]
        revised = stats["forecasts"]["revision"]
        w = revised["forward"]
        assert (w["n"], w["true"], w["false"], revised["still"]["true"],
                revised["reverse"]["true"]) == expected
        assert w["gains"] == 0
        assert stats["lateral_passes"] and not any(stats["timing_passes"].values())


def test_locks_and_minimum_sample():
    for path, digest in x.LOCKS.items():
        assert sha256(path.read_bytes()).hexdigest() == digest
    assert not x.passed(dict(forward=dict(n=12, absent=3), still={}, reverse={}))
