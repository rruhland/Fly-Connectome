import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.continual import clock_rebound as study


def test_approach_and_backtracking():
    q = np.zeros((7,5))
    q[:,1] = [0,.2,.4,.6,.8,1.,1.2]
    assert study.stats(q)["excursion"] == 0.
    q[-1,1] = .6
    for a in (q,-q):
        report = study.stats(a)
        assert report["turns"] == [0,1,0,0,0]
        assert abs(report["excursion"] - .4) < 1e-10 and abs(report["path"] - 1.4) < 1e-10


def test_single_follows_only_first_shoulder_hold():
    u = np.zeros((36,5))
    u[1:18,1] = .703125
    v = json.loads(subprocess.check_output(["node",str(study.SCRIPT)],
                   input=json.dumps(u.tolist())+"\n", text=True))
    for mode in ("plus","minus"):
        first = v["first"+mode.title()]
        assert first[:18] == v[mode][:18] and first[:18] != v["quiet"][:18]
        assert first[18:] == v["quiet"][18:] and first[18:] != v[mode][18:]


def test_coverage_and_original_expiry_windows():
    saved = json.loads((study.ROOT/"results.json").read_text())
    rows = saved["rows"]
    assert all(saved[k] == v for k,v in study.summarize(rows).items())
    assert len(rows) == 96 and len(saved["common"]) == 7
    old = json.loads(Path("artifacts/cl835_matched_rebound/results.json").read_text())
    baseline = {r["seed"]:r["windows"]["hold"]["assigned"] for r in old["rows"]
                if r["role"] == "body" and "hold" in r["windows"]}
    assert len(baseline) == 9
    for r in rows:
        if r["status"] != "hold":
            continue
        assert r["command"]["last"]["path"] == r["command"]["full"]["path"] == 0.
        w = r["motion"][study.ASSIGNED[r["sign"]]]
        assert abs(w["full"]["path"]-w["early"]["path"]-w["late"]["path"]) < 1e-10
        if r["role"] == "body":
            base = baseline[r["seed"]]
            assert abs(w["early"]["path"]-base["path_deg"]) < 1e-10
            assert w["early"]["turns"] == base["turns"]
