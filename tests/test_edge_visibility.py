from math import hypot, isclose
import json
from pathlib import Path

import pytest

from scripts.continual import edge_visibility as study


def archive():
    return json.loads((study.ROOT / "results.json").read_text())


def test_all_archived_edges_and_face_coordinates():
    d = archive()
    for name, digest in d["hashes"].items():
        assert study.run.base.digest(Path(name)) == digest
    original = json.loads(study.SCORES.read_text())
    expected = {(r["seed"], k): r for k, group in original["groups"].items()
                for r in group if r["end"] == "edge"}
    assert len(expected) == len(d["rows"]) == 46
    for row in d["rows"]:
        source = expected.pop((row["seed"], row["role"]))
        assert source["longest"] == row["longest"] and row["contacts"] == len(source["contacts"])
        prior, miss = row["prior"], row["miss"]
        assert prior["t"] == source["contacts"][-1][3] < miss["t"]
        assert not prior["miss"] and miss["miss"]
        assert isclose(hypot(*prior["xy_mm"]), source["contacts"][-1][2], abs_tol=1e-8)
        assert hypot(*miss["xy_mm"]) > study.RADIUS
        assert isclose(hypot(*miss["xy_mm"]), 1000*hypot(*miss["offset"]), abs_tol=1e-8)
        assert study.classify(*miss["xy_mm"]) == row["category"]
    assert not expected


def test_axis_and_diagonal_boundaries():
    assert study.classify(76, 0) == "inside"
    assert study.classify(-77, 35) == "across"
    assert study.classify(35, -77) == "along"
    assert study.classify(60, -60) == "diagonal"
    assert study.classify(-77, 77) == "both"


def test_causal_snapshots_and_unavailable_marks():
    d = archive()
    indexed = {(r["seed"], r["role"]): r for r in d["rows"]}
    for stream in study.study.STREAMS:
        for _, _, _, _, old in study.run.branches(stream):
            key = old["seed"], old["role"]
            if key not in indexed:
                continue
            row, _ = study.source.extend(old, {})
            scored = indexed.pop(key)
            for when, view, lead in [(scored["prior"]["t"], scored["previous"], 100),
                                     *((scored["miss"]["t"], v, int(k)) for k,v in scored["views"].items())]:
                now = view["now"]
                assert lead <= 1000*(when-now)+1.e-9 < lead+1000/30+1.e-8
                prefix = dict(trace=[t for t in row["trace"] if t["i"]/30 <= now],
                              detections=[m for m in row["detections"] if m["gate"]["read"] <= now])
                assert study.before(prefix, when, lead) == view
                if view["wrist"] is not None:
                    assert 0 <= now-view["wrist"]["stamp"] <= .085
    assert not indexed
    obs = {"shaft": None, "drift": {"vx": None}}
    mark = dict(wrist=dict(ball=[320, 45, 20], stamp=.5), gate=dict(read=.51))
    assert study.features(obs, [mark], .6)["x"] is None
    assert study.features(obs, [mark], .55)["radius"] is None
    with pytest.raises(AssertionError):
        study.features(obs, [mark], .505)


def test_summary_coverage_and_false_alarms():
    d = archive()
    assert all(v == d[k] for k,v in study.grade(d["rows"]).items())
    assert d["all"]["categories"] == dict(across=11, along=18, diagonal=17)
    assert d["long"]["n"] == 13 and len(d["long"]["seeds"]) == 3
    assert d["all"]["paired"] == dict(n=34, larger=34, miss_above=19, prior_above=3)
    assert d["by_seed"]["85408"]["paired"]["miss_above"] == 0
