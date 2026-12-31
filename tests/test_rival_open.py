"""CL2024. Public cue boundaries, held data isolation and exact direct responses."""
from pathlib import Path
import json
import numpy as np
import pytest

from scripts.continual import rival_open as policy
from scripts.continual import rival_open_score as score
from scripts.continual.rival_open_score import ROOT, matched, base

live = matched.live
capture = matched.trial.capture


def limits():
    return np.asarray(json.loads(Path("artifacts/cl1974_rally_extension/starts_909.json").read_text())["limits"])


def test_trigger_requires_consecutive_valid_reads(monkeypatch):
    early = np.array([-.39, 1.04, .55, -.9, -3.45, -.32])
    choice = policy.Onset()
    seen = []

    def ordinary(x):
        seen.append(x)
        return early.copy(), 0.

    monkeypatch.setattr(policy.arrival_clock, "flight", ordinary)
    packet = [.25, .77, 1.12, -.95, -3.55, -.05]
    for bad in (None, [0., .5, 1., -.6, -.85, 0.]):
        for _ in range(4):
            assert choice.update(packet) is None
        assert choice.update(bad) is None
    for _ in range(4):
        assert choice.update(packet) is None
    for y in (-.1, 0., .92):
        assert choice.update([.1, y, 1., -.6, -3.6, 0.]) is None
    assert not seen
    np.testing.assert_array_equal(choice.update(packet), early)
    early[0] = .29
    assert choice.update(packet) is None
    early[0] = .39
    early[2] = .9
    assert choice.update(packet) is None


def test_no_late_engagement_or_reentry(monkeypatch):
    first = live.Opening(None, None, limits())
    assert first.issue(None, np.zeros(5), np.ones(6)) is None
    assert first.finished
    assert first.issue(None, np.zeros(5)) is None
    assert first.onset is None
    with pytest.raises(ValueError):
        policy.code(None, None, None, None, None, "hidden")


def test_every_original_opening_is_covered():
    records = base.read(matched.RESULT)
    active = {tuple(r["index"]):r for r in records["rows"]}
    count = 0
    bank = base.bank()
    direction = live.load(set())
    for idx, p, r, cue, start, guess in capture.openings(capture.PATHS, set()):
        count += 1
        model = live.Opening(bank, direction, limits())
        for t, obs in enumerate(p["obs"][:cue+1]):
            if t == cue and start is not None:
                ref = active[idx]["results"]["learned"]["ref"]
            else:
                ref = obs[3]
            cmd = model.issue(obs[1], ref, r["choice"]["f"] if t == cue else None)
            if start is None or t < start:
                assert cmd is None
            else:
                row = active[idx]["results"]["learned"]
                np.testing.assert_allclose(cmd, (row["pre"] + row["tape"])[t-start], atol=1e-8, rtol=0.)
                assert np.max(abs(cmd)) <= .8
        if start is not None:
            assert model.onset == start and model.cue == cue
            assert model.issue(None, ref, recovering=True) is None
            assert model.finished and model.issue(None, ref) is None
            active.pop(idx)
        else:
            assert model.finished
    assert count == 96 and not active


def test_held_exclusion_and_symmetric_fit():
    plan = matched.hold
    files = set()
    record = score.checked(plan.LOCK, files)
    assert not any("cl930_pace_games" in p or "cl914_stroke_replication" in p for p in record["pins"])
    assert all(p in files for p in (capture.PLAN, plan.fit.PLAN, live.WEIGHTS))
    movement, _ = plan.chosen()
    z = live.load(set())
    np.testing.assert_array_equal(z, movement["direction"])
    a, b = [live.lattice.transform([side], np.zeros(11), z) for side in (1., -1.)]
    np.testing.assert_array_equal(a * np.array([-1., 1., 1., 1., -1.]*2+[1.]), b)


def test_recompute_clearance_tallies_and_carry():
    saved = json.loads(score.OUTPUT.read_text())
    current = score.analyze()
    assert saved.pop("cpu") > 0 and current.pop("cpu") > 0
    assert saved == current
    assert saved["grade_checks"] == 2226
    assert saved["samples"] == 19402 and not saved["overlap"]
    assert not saved["missing"]
    assert len(saved["responsive"]) == 10
    assert all(r["updates"] == 2 and r["after"] == 2 for r in saved["responsive"])
    assert sum(r["before"] for r in saved["responsive"]) == 16
    assert [r["total"] for r in saved["panels"].values()] == [24]*4
    combined = saved["combined"]
    assert combined["learned"]["fine"]["gained"] == [[1993, 23], [930, 5]]
    assert combined["learned"]["total"] == 170 and not combined["learned"]["stops"]
    for role in ("lag", "lead", "late_adjust"):
        assert not combined[role]["nominal"]["gained"]
    assert combined["rear"]["total"] == 154
