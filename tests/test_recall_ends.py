from itertools import groupby
import json
from pathlib import Path

from scripts.continual import recall_ends_score as audit

run, study = audit.run, audit.study


def archive():
    return json.loads((run.ROOT / "results.json").read_text())


def test_short_histories_are_independent_of_long_continuations():
    d = archive()
    prior = run.check_source()
    for path, h in d["hashes"].items():
        assert run.base.digest(Path(path)) == h
    assert d["waits"] == prior["waits"]
    assert d["before"] == prior["scores"]
    for stream in study.STREAMS:
        for slot in (0, 1):
            raw = study.sim.play.read(study.path(stream, slot))
            for role in study.roles(slot):
                history = []
                for row in (r for r in raw if r["role"] == role):
                    i = row["seed"] - 85401
                    record = d["histories"][role][i]
                    assert record["seed"] == row["seed"]
                    assert record["stream"] == stream and record["episodes"] == len(history) == i % 9
                    assert record["supported"] == prior["routes"][role][i]["sources"]
                    assert record["digest"] == audit.history_digest(history)
                    assert row["trace"][-1]["i"] == 59
                    history.append(study.validate_packets(row))
                assert len(history) == 9


def test_raw_activity_and_cutoffs():
    d = archive()
    batch = run.work(8)
    open_keys = {(old["role"], old["seed"]) for jobs in batch for *_, old in jobs}
    assert len(open_keys) == len(d["extensions"]) == 30
    assert open_keys == {(e["role"], e["seed"]) for e in d["extensions"]}
    for stream in study.STREAMS:
        for g, args, _, _, old in run.branches(stream):
            if old["level"] is None:
                assert all(not t["started"] and t["issued"] == old["prefix"]["origin"] for t in old["trace"])
                continue
            row, stages = audit.extend(old, {})
            score = d["groups"][old["role"]][2*g+old["offer"]]
            assert row["seed"] == score["seed"] and row["end"] == score["end"]
            assert (old["end"] is None) == bool(stages)
            assert [t["i"] for t in row["trace"]] == list(range(-15, int(score["horizon"] * 30)))
            flags = [h["speed"] > .05 and h["rise"] >= .045 for h in row["contacts"]]
            longest = max((sum(block) for flag, block in groupby(flags) if flag), default=0)
            assert score["active"] == flags and score["longest"] == longest
            if stages:
                assert row["trace"][:75] == old["trace"]
                assert row["detections"][:len(old["detections"])] == old["detections"]
                assert all(x["frames_added"] > 0 for x in stages)


def test_paired_deletions_and_stream_coverage():
    d = archive()
    assert all(v == d[k] for k, v in audit.grade(d["groups"]).items())
    for k in study.ROLES:
        assert len(d["groups"][k]) == 12 and len(d["waits"][k]) == 6
        assert [v[k]["n"] for v in d["visits"]] == [4, 4, 4]
        assert [v[k]["n"] for v in d["streams"]] == [6, 6]
        assert d["tools"]["rigid"][k]["n"] == d["tools"]["flex"][k]["n"] == 6
    for effect in d["effects"].values():
        for field in ("active", "band", "eight"):
            values = [r[field] for r in effect["records"]]
            groups = [sum(values[i:i+2]) for i in range(0, 12, 2)]
            assert effect[field]["by_group"] == groups
            assert effect[field]["drop_best"] == sum(values)-max(values)
            assert effect[field]["drop_best_group"] == sum(groups)-max(groups)
            assert effect[field]["without_common"] == sum(
                r[field] for r in effect["records"] if r["seed"] != d["omitted"])


def test_wait_statistics_and_long_fork_exclusion():
    d = archive()
    assert not d["censored"]
    assert not any(s["amended"] for e in d["extensions"] for s in e["stages"])
    rows = {row["seed"]: (history, row) for _, _, _, history, row in run.branches(0)
            if row["role"] == "recall"}
    history, original = rows[85404]
    assert len(history) == 3 and rows[85403][1]["level"] is None
    assert d["histories"]["recall"][3]["supported"] == [85401, 85402, 85403]
    fork, _ = audit.extend(original, {})
    assert rows[85405][0] == [*history, study.validate_packets(original)]
    assert rows[85405][0] != [*history, study.validate_packets(fork)]
    assert original["trace"][-1]["mass"][3] > .6 and fork["trace"][-1]["mass"][3] > .6
