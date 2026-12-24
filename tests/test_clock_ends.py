from itertools import groupby
import json
from pathlib import Path

from scripts.continual import clock_ends_score as audit

run = audit.run


def archive():
    return json.loads((run.ROOT / "results.json").read_text())


def test_complete_flights_and_original_preparations():
    d = archive()
    original = run.check_source()
    for path, digest in d["hashes"].items():
        assert run.base.digest(Path(path)) == digest
    assert d["waits"] == original["waits"]
    assert all(len(w) == 4 and not any(t["allowed"] or t["wrote"] for t in w) for w in d["waits"].values())
    assert [(k, seed) for _, k, seed in run.tasks()] == [(e["role"], e["seed"]) for e in d["extensions"]]
    assert len(d["extensions"]) == 20
    for g in run.study.SETTINGS:
        for row, args, delivery in run.cases(g):
            key, level, angle, j, role, estimate = args
            if role == "carry":
                carried = delivery
            if role == "frozen":
                assert carried == delivery
            if level is None:
                continue
            score = d["groups"][role][3*g+j]
            assert score["seed"] == key["seed"]
            if row["end"] is None:
                (seconds, path, row), = run.extended(row)
                assert score["horizon"] == seconds == 8
                tail = run.sim.play.read(path)
                assert [t["i"] for t in tail["trace"]] == list(range(60, 240))
                assert len(tail["detections"]) == sum(len(t["obs"]["samples"]) for t in tail["trace"]) > 0
            assert score["end"] == row["end"] and row["end"] in ("edge", "settled")
            flags = [h["speed"] > .05 and h["rise"] >= .045 for h in row["contacts"]]
            assert flags == score["active"] and not flags[0]
            assert max((sum(seq) for active, seq in groupby(flags) if active), default=0) == score["longest"]
            assert role != "frozen" or score["updates"] == 0


def test_full_score_and_room_deletions():
    d = archive()
    assert all(d[k] == v for k, v in audit.grade(d["groups"]).items())
    for role, effects in d["effects"].items():
        for ref, effect in effects.items():
            for k in ("active", "band", "eight"):
                values = [r[k] for r in effect["records"]]
                totals = [sum(values[i:i+3]) for i in range(0, 12, 3)]
                assert effect[k]["by_group"] == totals
                assert effect[k]["drop_best"] == sum(values) - max(values)
                assert effect[k]["drop_best_group"] == sum(totals) - max(totals)
                assert effect[k]["without_common"] == sum(r[k] for r in effect["records"]
                                                         if r["seed"] != d["omitted"])


def test_matched_expiry_common_support():
    d = archive()
    data = d["rebound"]
    assert audit.rebound(data["rows"]) == data
    assert len(data["rows"]) == 60
    for item in data["rows"]:
        if item["status"] != "hold":
            assert item["seed"] not in data["common"]
            continue
        score = next(r for r in d["groups"][item["role"]] if r["seed"] == item["seed"])
        assert item["stop"] - 45 == round(score["stopped"] * 30)
        assert item["extension"] == max(0, item["stop"] + 16 - (45 + score["horizon"] * 30))
        assert item["command"]["full"]["path"] == 0
        for values in item["motion"].values():
            assert 0 <= values["full"]["excursion"] <= values["full"]["path"]


def test_pending_rises_and_early_outcomes():
    d = archive()
    prior = json.loads(run.prior.RESULT.read_text())
    corrections = []
    for item in d["extensions"]:
        for field in ("accepted", "second", "pair", "triple"):
            assert item["before"][field] == item["after"][field]
        seed, role = item["seed"], item["role"]
        old = next(r for r in prior["groups"][role] if r["seed"] == seed)
        new = next(r for r in d["groups"][role] if r["seed"] == seed)
        changed = [i+1 for i, (a, b) in enumerate(zip(old["active"], new["active"])) if a != b]
        assert changed == item["stages"][0]["amended"]
        if changed:
            assert changed == [len(old["active"])] and new["active"][changed[0]-1]
            corrections.append((seed, role, changed[0]))
    assert corrections == [(84505, "local", 6), (84505, "carry", 6), (84513, "frozen", 7)]
