"""CL2004. Public inputs, timing, coverage and native evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import rival_center as baseline, rival_center_motion as motion
from scripts.continual import rival_center_score as stats
from scripts.continual.rival_center_score import trial, native, ROOT, pilot, checks


def test_eligibility_only_for_wait_and_rejoin():
    f = [0., 1.2, .39, .1, -3., 0.]
    assert baseline.enabled(f, "wait") and baseline.enabled(f, "rejoin")
    assert not baseline.enabled(None, "wait")
    for label in ("opening", "high_rear", "high_front", "high_rejoin", "wide", "low"):
        assert not baseline.enabled(f, label)
    for i, v in ((0, .20), (0, -.20), (1, 1.16), (2, .55), (2, 0.)):
        x = f.copy()
        x[i] = v
        assert not baseline.enabled(x, "wait")


def test_practice_symmetry_and_support():
    files = set()
    x, z = trial.support.load(files)
    assert len(x) == 2766+5532 and z.shape == (len(x), 11)
    assert x[:, 2].min() < .32 and x[:, 4].min() < -4.
    with np.load(trial.support.BANK) as d:
        a, b = np.split(d["keys"], 2)
        np.testing.assert_array_equal(b, a*[-1., 1., 1., -1., 1., 1.])
    assert np.isfinite(motion.read((x, z), np.array([0., 1.30, .36, -.5, -4., .3]))).all()


def test_settle_at_endpoint_and_prior_continuity():
    z = np.r_[[.1, -.91, -1.23, .44, -.5], [.01, .025, .016, -.04, -.02], 25.]
    start = trial.support.fit.START
    path = motion.reach(z, start, np.zeros(5), 46)
    np.testing.assert_array_equal(path[0], start)
    np.testing.assert_allclose(path[25], z[:5], atol=1.e-12)
    np.testing.assert_allclose(path[25]-path[24], z[5:10], atol=1.e-12)
    np.testing.assert_allclose(path[-1], path[-3], atol=1.e-12)


def test_causal_replan_and_command_limit(monkeypatch):
    observed = []
    f = np.array([.11, 1.24, .43, .1, -3.3, .2])
    bank = trial.support.load(set())
    limits = np.array([[.087]*5, [-2.]*5, [2.]*5])
    def update(track):
        observed.append(len(track))
        return (7, f+[.04, .06, -.03, 0., -.1, .13]) if len(track) == 8 else None
    monkeypatch.setattr(motion, "renewed", update)
    def play(role):
        q = trial.support.fit.START.copy()
        drive = motion.Drive(bank, limits, f, q, role)
        tape = []
        for j in range(48):
            u = drive.issue(j, q, q, None)
            tape.append(u)
            q = np.clip(q+limits[0]*u, *limits[1:])
        assert np.max(np.abs(tape)) <= .8 and not np.any(tape[46:])
        return np.asarray(tape), drive
    fixed, _ = play("cue")
    renewed, actor = play("optical")
    np.testing.assert_array_equal(fixed[:7], renewed[:7])
    assert actor.revision == 7 and not np.array_equal(fixed[7:], renewed[7:])
    assert observed == list(range(1, 9))
    with pytest.raises(ValueError):
        actor.issue(5, f, f, None)
    with pytest.raises(ValueError):
        motion.Drive(bank, limits, f, f, "unknown")


def test_no_replay_leakage_and_stable_ranking():
    records = {k: {"stable": 1, "legal": 2, "hit": 3} for k in motion.ROLES}
    assert trial.select(records) == "cue"
    records["measured"]["hit"] += 1
    assert trial.select(records) == "measured"
    records["optical"]["stable"] += 1
    assert trial.select(records) == "optical"
    actual = native.read(trial.DEV)
    for row in actual["rows"]:
        k = row["revisions"]["optical"]
        assert k is not None
        results = row["results"]
        assert results["cue"]["tape"][:k] == results["optical"]["tape"][:k]
        assert all(not a["reason"] for a in row["guards"].values())
    assert trial.chosen(set()) == "optical"


def test_recalculate_all_evidence():
    previous = json.loads(stats.OUT.read_bytes())
    result = stats.analyze()
    assert result.pop("cpu") > 0 and previous.pop("cpu") > 0
    assert result == previous
    assert result["guard_checks"] == 66 and not result["guard_stops"]
    assert result["checks"] == 1869
    x = result["pilot"]["totals"]
    assert x["stock"]["n"] == 66 and x["stock"]["stable"] == 46
    assert all(row["wins"][0] == 49 for row in x.values())
    assert result["development"]["totals"]["optical"]["wins"] == [0, 5, 2]
    assert result["high"]["totals"]["optical"]["gained"] == [1, 1]
    assert result["joint"]["totals"]["optical"]["gained"] == [0, 0]
    assert all(result[p]["totals"]["optical"]["displaced"] == [0, 0] for p in ("high", "joint"))
    assert result["pins"][str(checks.PLAN)] == checks.LOCK


def test_complete_pin_chain():
    paths = set()
    for f in (pilot.TRIAL, trial.DEV, trial.TRANSFER, checks.OUT):
        trial.checked(f, paths)
    assert pilot.PLAN in paths and trial.support.PLAN in paths
    assert Path(motion.__file__).relative_to(Path.cwd()) in paths
    assert ROOT/"FIT.md" in paths
