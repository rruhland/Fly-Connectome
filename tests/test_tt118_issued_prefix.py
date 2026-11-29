import numpy as np
import pytest

from scripts.experimental import tt118_issued_prefix as tt


def test_prefix_does_not_merge_again_after_diverging():
    # Last field is native time, second is a stand-in for solver/geometry.
    tape = np.array([
        [[1., 2., .1], [2., 4., .2], [4., 8., .3]],
        [[1., 2., .1], [3., 6., .2], [4., 8., .3]],
        [[1., 2., .1], [3., 6., .2], [np.nan]*3],
        [[1., 2., .1], [3., 6., .2], [np.nan]*3],
    ])
    targets = np.arange(12, dtype=float).reshape(4, 3, 1)
    report = tt.prefix_counts(targets, tape, nu=1, micro=1)
    assert report["native_microsteps"] == 10
    assert report["distinct_prefix_microsteps"] == 5
    assert report["depth"]["3"] == {"reached": 2, "issued_groups": 2}
    assert report["full_issued_groups"] == 3
    assert report["distinct_nominal_full_aliases"] == 1
    targets[3] = targets[2]
    assert tt.prefix_counts(targets, tape, 1, 1)["distinct_nominal_full_aliases"] == 0


def test_same_commands_require_identical_native_state():
    tape = np.array([[[1., 2., .1]], [[1., 3., .1]]])
    with pytest.raises(ValueError, match="changed native body/ball state"):
        tt.prefix_counts(np.zeros((2, 1, 1)), tape, 1, 1)


def test_saved_proof_covers_all_preassigned_forks():
    d = tt._read(tt.OUT)
    assert d["complete"] and d["protocol"] == tt._hash(tt.PLAN)
    assert [r["case"] for r in d["rows"]] == tt._read(tt.PLAN)["cases"]
    report = tt.summarize(d)
    assert report == d["summary"]
    assert report["candidates"] == report["nominal_unique"]
    assert report["distinct_prefix_microsteps"] + report["exact_shared_state_checks"] == report["native_microsteps"]
    assert report["strata"]["no_plan"]["candidates"] > 0
