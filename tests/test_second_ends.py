"""File-only checks on CL826 coverage, time and full-flight results."""
from itertools import groupby
import json
from pathlib import Path

import pytest

from scripts.continual import second_ends_score as score

study = score.study


def test_every_open_flight_and_terminal_classification():
    data = json.loads((score.ROOT / "results.json").read_text())
    for path, digest in data["hashes"].items():
        assert study.digest(Path(path)) == digest
    paths = set()
    initial = {role: [] for role in study.ROLES}
    ending = {role: [] for role in study.ROLES}
    waits = {role: 0 for role in study.ROLES}
    for _, _, row in study.sources({}):
        role, seed = row["role"], row["seed"]
        if row["level"] is None:
            waits[role] += 1
            continue
        initial[role].append(score.measured(row))
        contacts = row["contacts"]
        last = 59
        end = row["end"]
        for horizon in (8, 30):
            if end is not None:
                break
            path = study.path(role, seed, horizon)
            paths.add(path)
            tail = study.sim.play.read(path)
            assert (tail["role"], tail["seed"]) == (role, seed)
            assert [t["i"] for t in tail["trace"]] == list(range(last + 1, horizon * 30))
            assert len(tail["detections"]) == sum(len(t["obs"]["samples"]) for t in tail["trace"])
            for i, old in enumerate(contacts):
                new = tail["contacts"][i]
                assert dict(new, rise=old["rise"]) == old and new["rise"] >= old["rise"]
            assert all(last / 30 < h["time"] <= horizon for h in tail["contacts"][len(contacts):])
            last = horizon * 30 - 1
            contacts, end = tail["contacts"], tail["end"]
        assert end is not None or last == 899
        finished = score.measured(dict(row, contacts=contacts, end=end))
        flags = [h["rise"] >= .045 and h["speed"] > .05 for h in contacts]
        assert finished["longest"] == max([len(list(g)) for active, g in groupby(flags) if active] + [0])
        ending[role].append(finished)
    assert paths == set(score.ROOT.glob("*.json.gz"))
    assert waits == data["waits"]
    assert ending == data["groups"]
    assert all(data[k] == v for k, v in score.grade(initial, ending, data["extensions"]).items())


def test_prefix_guard_and_unfinished_rise():
    row = dict(seed=42, role="a", trace=[{"i": 59}], detections=[{"sample": 1}],
               contacts=[dict(rise=.03, speed=.2)], end=None)
    raised = dict(row, contacts=[dict(rise=.12, speed=.2)])
    assert study.complete_offer.compare(row, raised)["contacts"] == raised["contacts"]
    assert score.measured(row)["active"] == [False]
    assert score.measured(raised)["active"] == [True]
    for altered in (dict(trace=[{"i": 58}]), dict(detections=[]),
                    dict(contacts=[dict(rise=.12, speed=.21)])):
        with pytest.raises(AssertionError):
            study.complete_offer.compare(row, dict(raised, **altered))


def test_matched_release_sensitivity_and_revised_rises():
    data = json.loads((score.ROOT / "results.json").read_text())
    assert (data["open_two"], data["open_eight"], data["censored"]) == (18, 4, 0)
    assert data["omitted"] == 81420
    assert len(data["scores"]) == 14
    assert all(not s["changed_pairs"] and not s["changed_fourths"] for s in data["scores"].values())
    added, in_band = {}, {}
    changed = []
    for e in data["extensions"]:
        seed = e["seed"]
        old, new = e["before"], e["checkpoints"][-1]
        added[seed] = added.get(seed, 0) + sum(new["active"]) - sum(old["active"])
        in_band[seed] = in_band.get(seed, 0) + new["band"] - old["band"]
        for checkpoint in e["checkpoints"]:
            for j, (a, b) in enumerate(zip(old["active"], checkpoint["active"])):
                if a != b:
                    assert b and j == len(old["active"]) - 1
                    changed.append((seed, e["role"], checkpoint["horizon"], j + 1))
            old = checkpoint
    assert added == {81420: 141, 81438: 2, 81416: 0}
    assert in_band == {81420: 67, 81438: 0, 81416: 0}
    assert set(changed) == {(81420, "rotated", 8, 7), (81420, "return", 8, 7),
                            (81420, "update", 30, 23), (81420, "table", 30, 24)}
    assert max(s["without_common"]["best"] for s in data["scores"].values()) == 7
    assert data["scores"]["rotatedTool"]["full"]["best"] == 43
