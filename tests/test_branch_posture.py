"""CL443. Preserve pre-receipt equality and score failures against the pilot."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import branch_posture as branch, branch_posture_score as scorer


def test_one_bit_removes_pan_and_roll():
    common = np.array([0., -1., -.25, .7, -1.2])
    for extended in (True, False):
        one = branch.posture([True, extended, True], "one", common)
        np.testing.assert_array_equal(one, branch.posture([False, extended, False], "one", common))
        np.testing.assert_array_equal(one[[0, 4]], common[[0, 4]])
        goal = branch.posture([True, extended, False], "three", common)
        assert branch.code(goal) == [True, extended, False]
        other = branch.posture([True, extended, False], "wrong", common)
        assert branch.code(other) == [True, not extended, False]


def test_delivery_of_coarse_and_full_information():
    limits = np.array([[.1]*5, [-2.]*5, [2.]*5])
    arm = np.zeros(5)
    def act(t, sign):
        return branch.action(t, 2, 5, arm, np.ones(5), np.full((16, 5), sign), 12,
                             arm, limits)[0]
    np.testing.assert_array_equal(act(1, -1), np.zeros(6))
    np.testing.assert_array_equal(act(2, -1), [.8]*5+[0.])
    np.testing.assert_array_equal(act(4, -1), act(4, 1))
    np.testing.assert_array_equal(act(5, -1), [-.8]*5+[0.])


def test_stability_needs_both_shifts_and_clearance():
    sample = dict(dz=0., valid=True, hit=dict(ball=[0., -1.4, .95]), paid=True,
                  same=[True]*3, blocked=[], actions=[[.3]*5])
    trial = dict(nominal=sample, shifts=[dict(sample, dz=d) for d in (-.001, .001)])
    assert scorer.grade(trial)["stable"]
    broken = deepcopy(trial)
    broken["shifts"][1].update(valid=False, blocked=[[5, "test"]])
    assert not scorer.grade(broken)["stable"]
    broken["shifts"][0]["actions"] = [[.6]*5]
    with pytest.raises(AssertionError):
        scorer.grade(broken)


def test_pinned_report():
    actual = scorer.report()
    assert actual == json.loads((branch.ROOT/"results.json").read_bytes())
    assert actual["stats"]["original"]["all"]["legal"] == 6
    assert actual["stats"]["common"]["all"]["legal"] == 0


def test_stimulus_times_and_every_coarse_command_against_archive():
    import gzip
    from scripts.continual import shared_preparation as study

    limits = study.old.study.game.motor.Motor(False).limits[:, :5]
    sources = {(r["player"], r["launch"], r["leg"]): (r, p, t)
               for r, p, t in study.cases(set())}
    for slot in range(2):
        with gzip.open(branch.ROOT/f"part-{slot}.json.gz") as f:
            for item in json.load(f)["rows"]:
                r, p, start = sources.pop(tuple(item["key"]))
                at = round(r["cue"] + r["fits"]["free"]["clock"])
                receipt = next(t for t in range(start, r["first"]) if p["obs"][t][0])
                bits = branch.code(r["reference"][at-5])
                assert [receipt, at, bits, start, r["first"]] == [
                    item[k] for k in ("receipt", "at", "bits", "start", "first")]
                for role, trial in item["trials"].items():
                    for run in [trial["nominal"], *trial["shifts"]]:
                        if run["hit"]:
                            assert run["hit"]["step"] > at-6
                        ref = np.array(p["obs"][start][3])
                        goal = branch.posture(bits, role, r["target"])
                        for t, cmd in enumerate(run["actions"], start):
                            if role == "original":
                                assert cmd == p["actions"][t]
                            else:
                                expect, ref = branch.action(t, receipt, r["first"], r["target"],
                                                          goal, r["reference"], at, ref, limits)
                                assert expect.tolist() == cmd
    assert not sources
