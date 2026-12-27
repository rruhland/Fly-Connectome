import gzip
import json
import numpy as np
import pytest
from scripts.continual import gap_evidence as study, gap_evidence_review as review


def example():
    return json.loads((study.ROOT/"example.json").read_bytes())


def test_ordered_input():
    marks = [(-5.,-3.,.25),(0.,0.,.3),(1.,1.,.4)]
    assert study.reduce_marks(marks,[0.,1.],np.zeros((2,3)),"40") is None
    with pytest.raises(ValueError):
        study.reduce_marks(marks[::-1],[0.,1.],np.zeros((2,3)),"40")
    with pytest.raises(ValueError):
        study.reduce_marks(marks,[0.,0.],np.zeros((2,3)),"40")


def test_valid_file_and_missing_values():
    r = example()
    s = review.report([r,r])
    assert s["records"][0]["contrasts"]>0 and "notice" in s
    for t in r["marks"]:
        t[1] = None
    assert "running_proxy" not in review.report([r])["records"][0]


def test_refuse_late_or_demo():
    r = example()
    r["summary"]["demo"] = True
    with pytest.raises(ValueError):
        review.report([r])
    r = example()
    r["samples"][0]["stamp"] = r["samples"][0]["sampled"]+1.
    with pytest.raises(ValueError):
        review.report([r])


def test_reference_reproduced():
    data = json.loads(gzip.decompress(study.RESULT.read_bytes()))
    original = json.loads(gzip.decompress(study.study.REPORT.read_bytes()))
    assert len(data["examples"])==96
    for name,r in data["report"]["full"].items():
        assert r["trace"]==original["paths"][name]["paths"]["carry"]
        assert r["stats"]==original["report"][name]["carry"]
        assert not r["changed"]
    assert list(data["desk"])==[str(i) for i in range(51,59)]
    assert sum(r["n"] for r in data["desk"].values())==225


def test_format():
    data = json.loads((study.ROOT/"format.json").read_bytes())
    assert len(data["records"])==96
    for r in data["records"]:
        a,b = r["source"],r["from_file"]["full"]
        assert (a is None)==(b is None)
        if a:
            assert abs(a["r"]-b["r"])<1.e-9
