from pathlib import Path
import numpy as np
import json
import gzip
import pytest
from scripts.continual import rival_clear47 as guard, rival_clear47_score as scoring


class Body:
    def __init__(self):
        self.gap = .1

    def pose(self,q):
        frame = np.zeros((len(q),6))
        frame[:,2] = .76+.076+self.gap - q[:,2]
        return frame


def fixture():
    a = Body()
    v = np.ones(5)
    control = guard.Support((a,np.zeros(3)), np.array([.086*v,-2.*v,2.*v]),np.zeros(5))
    return a,control


def test_no_shift_far_from_plane_and_without_lag():
    a,b = fixture()
    rest = np.zeros(5)
    value = np.ones(5)*.1
    np.testing.assert_array_equal(b.issue(rest,rest,value),value)
    assert b.lift==0.
    a.gap = .002
    b.issue(rest,rest,value)
    assert b.lift==0.


def test_bounded_and_finite():
    a,b = fixture()
    a.gap = .001
    rest = np.zeros(5)
    target = rest.copy()
    target[2] = -.02
    for _ in range(6):
        u = b.issue(rest,target,np.ones(5))
        assert 0.<b.lift<=.005 and np.all(abs(u)<=.8)
    assert b.velocity <= .002


def test_report_rejects_incomplete_comparison():
    path = scoring.ROOT/"carry.json.gz"
    a = json.loads(gzip.decompress(path.read_bytes()))["rows"]
    result = scoring.report(a)
    assert not result["lost"] and result["changed"][-1]["minimum_mm"][0] < 0.
    assert result["changed"][-1]["minimum_mm"][1] > 1.
    row = next(r for r in a if "results" in r)
    row["results"]["support"]["clearance"]["samples"] -= 1
    with pytest.raises(AssertionError):
        scoring.report(a)
