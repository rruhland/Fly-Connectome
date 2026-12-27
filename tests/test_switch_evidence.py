import json
import gzip
from pathlib import Path

import numpy as np


ROOT = Path("artifacts/cl1925_switch_evidence")


def load(name):
    return json.loads(gzip.decompress((ROOT/(name+".json.gz")).read_bytes()))


def test_finalist_freshness_and_contact_checks():
    data = load("results")
    assert len(data["proofs"])==100
    assert all(not e["removed"] for e in data["proofs"])
    assert len(data["rows"])==48
    for r in data["rows"]:
        assert r["seed"]==192501+r["i"]
        assert r["first_command"] is None or r["first_visual"] is None or r["first_command"]<r["first_visual"]
        for k in ("rehearsal","mixed"):
            q = r[k]
            assert q["n"]==q["shifts"][6]
            assert min(q["shifts"])==q["floor"]
            assert q["strong"]<=q["floor"]


def test_schedule_follows_chosen_records_only():
    hist = load("history")
    arms = {(r["i"],r["panel"]):r for r in load("results")["rows"]}
    assert len(hist["robust"])==11
    for s,records in hist["paths"].items():
        for name,path in records.items():
            assert len(path)==24
            for i,t in enumerate(path):
                law = s.startswith("speed")^(s.endswith("first") and i%6 in (2,3))
                expected = arms[i,("constant","speed")[law]][("rehearsal","mixed")[t["j"]]]
                assert expected["n"]==t["n"]
                if name=="context":
                    before = .5 if not i%6 else .2+.6*path[i-1]["update"]
                    assert np.isclose(t["prior"],before)
                    assert t["j"]==int(before>.5)
            assert sum(t["n"] for t in path)==hist["report"][s][name]["n"]


def test_exploratory_comparisons_use_repeated_releases():
    robust = load("history")["robust"]
    for name in ("rehearsal","mixed","truth","oracle"):
        assert len({tuple(g[name]) for g in robust.values()})==1
