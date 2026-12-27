import json
import gzip
import numpy as np
import pytest
from scripts.continual import recognize_motion_report as report


def read(file):
    return json.loads(gzip.decompress(file.read_bytes()))


def test_threshold():
    assert report.action("carry",dict(carry=.699))==0
    assert report.action("carry",dict(carry=.700))==1
    assert report.action("mixed",{})==1 and report.action("rehearsal",{})==0


def test_ignored_outcomes():
    row = dict(lesson=report.model.lesson([[2.,.62],[1.,.79]]),n=1,floor=1)
    reject = dict(lesson=report.model.lesson([[2.,.52]]),n=99,floor=99)
    rows = [dict(i=i,rehearsal=row,mixed=row) for i in range(6)]
    chosen = report.run(rows,"carry")
    assert set(t["j"] for t in chosen)=={0,1}
    for r,t in zip(rows,chosen,strict=True):
        r[report.ROLES[1-t["j"]]] = reject
    assert report.run(rows,"carry")==chosen


def test_exact_preparation():
    data = read(report.RESULT)
    assert len(data["proofs"])==100 and len(data["rows"])==48
    assert all(not t["removed"] for t in data["proofs"])
    assert sorted((r["panel"],r["i"]) for r in data["rows"])==[
        (k,i) for k in ("constant","speed") for i in range(24)]
    for r in data["rows"]:
        a,b = (r[k] for k in report.ROLES)
        assert a["start"]==b["start"] and a["state"]==b["state"]
        if r["first_command"] is not None:
            assert r["first_command"]>=r["start"]
            if r["first_visual"] is not None:
                assert r["first_visual"]>r["first_command"]
        for s in (a,b):
            assert s["n"]==s["shifts"][6] and s["floor"]==min(s["shifts"])
            assert s["high"]==s["upper"][6] and s["strong"]==min(s["upper"])
            assert np.all(np.array(s["upper"])<=s["shifts"])


@pytest.mark.parametrize("k",report.SERIES)
def test_chronology(k):
    data = read(report.REPORT)
    samples = {(r["panel"],r["i"]):r for r in read(report.RESULT)["rows"]}
    paths = data["paths"][k]
    for name,trace in paths["paths"].items():
        rows = [samples[law,i] for i,law in enumerate(paths["laws"])]
        assert len(trace)==24
        for i in range(0,24,6):
            first = trace[i]
            assert first["lessons"]==0
            if name in report.model.MODES:
                assert first["j"]==0
            expected = report.run(rows[i:i+6],name)
            assert expected==trace[i:i+6]
        score = data["report"][k][name]
        assert score["n"]==sum(t["n"] for t in trace)
        assert score["n"]==sum(score["reach"])
        assert score["n"]<=data["report"][k]["oracle"]["n"]
