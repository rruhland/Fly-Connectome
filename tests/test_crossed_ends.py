from itertools import groupby
import json
from pathlib import Path

from scripts.continual import crossed_ends_score as audit

run = audit.run


def archive():
    return json.loads((run.ROOT / "results.json").read_text())


def test_full_roster_receipts_and_active_flags():
    d = archive()
    for p, digest in d["hashes"].items():
        assert run.digest(Path(p)) == digest
    source = run.check_source()
    assert d["waits"] == source["waits"]
    assert all(len(w) == 6 and all(not r["allowed"] for r in w) for w in d["waits"].values())
    assert all(v == d[k] for k, v in audit.grade(d["groups"]).items())
    tasks = run.tasks()
    assert [(k, seed) for _, k, seed in tasks] == [(e["role"], e["seed"]) for e in d["extensions"]]
    assert sum(len(e["stages"]) for e in d["extensions"]) == 15
    for e in d["extensions"]:
        assert not any(s["amended"] for s in e["stages"])
        for field in ("accepted", "second", "pair", "triple"):
            assert e["before"][field] == e["after"][field]
    for g in range(6):
        for _, old in run.cases(g):
            role, seed = old["role"], old["seed"]
            if old["level"] is None:
                assert all(not t["started"] and t["issued"] == old["prefix"]["origin"] for t in old["trace"])
                continue
            row, horizon = old, 2
            for horizon, path, current in run.extended(old):
                assert [t["i"] for t in current["trace"]] == list(range(-15, horizon * 30))
                tail = run.sim.play.read(path)
                assert len(tail["detections"]) == sum(len(t["obs"]["samples"]) for t in tail["trace"]) > 0
                row = current
            score = d["groups"][role][seed-83401]
            assert score["seed"] == seed and score["horizon"] == horizon
            assert score["end"] == row["end"] and row["end"] in ("edge", "settled")
            flags = [h["speed"] > .05 and h["rise"] >= .045 for h in row["contacts"]]
            assert flags == score["active"] and not flags[0]
            assert max((sum(items) for active, items in groupby(flags) if active), default=0) == score["longest"]
            assert role != "frozen" or score["updates"] == 0


def complete(row):
    final = row
    for _, _, current in run.extended(row):
        final = current
    return final


def test_zero_preparation_matches_through_last_hit():
    same = []
    for g in range(6):
        cases = iter(run.cases(g))
        for _ in range(4):
            a, b, c = (next(cases)[1] for _ in run.ROLES)
            assert b["prefix"] == c["prefix"] and a["estimate"] == 0.
            if b["level"] is None or any(b["prefix"]["origin"]):
                continue
            same.append(b["seed"])
            assert a["prefix"] == b["prefix"]
            a, b = complete(a), complete(b)
            assert a["contacts"] == b["contacts"] and a["detections"] == b["detections"]
            assert [t["issued"] for t in a["trace"]] == [t["issued"] for t in b["trace"]]
    assert same == [83402, 83412, 83415]


def test_paired_deletions_and_early_tradeoffs():
    d = archive()
    assert d["omitted"] == 83415
    assert [d["trimmed"][k]["without_common"]["all_active"] for k in run.ROLES] == [33, 59, 35]
    for role in ("learn", "frozen"):
        effect = d["effects"][role]
        assert effect["second"]["net"] == -1
        assert not any(effect[k]["losses"] for k in ("pair", "triple", "eight"))
        for field in ("active", "band", "eight"):
            values = [r[field] for r in effect["records"]]
            groups = [sum(values[i:i+3]) for i in range(0, 18, 3)]
            assert effect[field]["drop_best"] == sum(values) - max(values) > 0
            assert effect[field]["drop_best_group"] == sum(groups) - max(groups) > 0
    assert sum(r["active"] for r in d["effects"]["frozen"]["records"]
               if r["flex"] and r["seed"] != 83415) == 0
