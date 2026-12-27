"""CL1843. Attribution, availability and timing controls on captured histories."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import response_split as split


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope="module")
def data():
    return read(split.ROOT/"results.json.gz")


def test_innovation_does_not_move_the_covariance():
    state = np.r_[np.zeros(24), np.arange(576)]
    bank = [(np.zeros(3), np.full((3, 8), .9), np.full((3, 8), .5))]
    full, old, learned = [split.estimate(state, bank, mode)[0]
                          for mode in ("association", "prior", "innovation")]
    np.testing.assert_allclose(learned[:24], .4/1.08)
    np.testing.assert_allclose(old[:24], .5/1.08)
    np.testing.assert_allclose(full-state, old-state+learned-state)
    for v in (full, old, learned):
        np.testing.assert_array_equal(v[24:], state[24:])


def test_missing_controls_keep_zero_mass():
    state = np.zeros(600)
    full = [(np.zeros(3), np.ones((3, 8)), np.zeros((3, 8)))]
    empty = [(np.zeros(3), None, np.zeros((3, 8)))]
    _, w, omitted = split.estimate(state, full, "swap", empty)
    assert omitted == w.sum() > 0
    with pytest.raises(ValueError):
        split.estimate(state, full, "complete", empty)
    for mode in split.ROLES:
        a, w, omitted = split.estimate(state, empty, mode, full)
        assert omitted == w.sum() == 0.
        np.testing.assert_array_equal(a, state)


def test_no_future_donor_filter():
    availability = [[True, True], [True, False], [True, True]]
    assert split.donor(0, availability, [0]) == 1
    assert split.donor(0, availability, [0, 1]) == 2
    assert split.donor(2, availability, [0]) == 0
    with pytest.raises(ValueError):
        split.donor(0, availability[:2], [1])


def test_prior_study_reproduction(data):
    pins = data["pins"]
    assert all(sha256(Path(f).read_bytes()).hexdigest() == digest for f, digest in pins.items())
    reference = read(Path("artifacts/cl1840_kernel_recall/results.json.gz"))
    for panel, result in data["panels"].items():
        original = reference["panels"][panel]["rows"]
        for row, prev in zip(result["rows"], original, strict=True):
            assert row["seed"] == prev["seed"]
            assert bool(row["errors"]) == bool(prev["errors"])
            for k, key in (("ready", "ready"), ("association", "selected"), ("swap", "swap")):
                assert row["play"][k] == prev["play"][k]
                assert row["errors"].get(k) == prev["errors"].get(key)


def test_original_swap_missing_slots_and_repair(data):
    lost = {}
    for name, result in data["panels"].items():
        width = 6 if name == "original" else 4
        rows = result["rows"]
        fixed = {}
        for r in rows:
            g, slot = divmod(r["i"], width)
            late, complete = r["donors"]["late"], r["donors"]["complete"]
            assert fixed.setdefault(g, late) == late
            assert late != g and complete != g
            assert all(rows[late*width+i]["errors"] for i in range(width))
            for role in ("association", "swap", "complete", "late", "foreign_prior", "foreign_innovation"):
                weights = r["play"][role]["weights"]
                assert len(weights) == slot
                assert sum(weights) == pytest.approx(r["mass"])
                if role in ("complete", "foreign_prior", "foreign_innovation"):
                    for i, a in enumerate(weights):
                        assert not a or rows[complete*width+i]["errors"]
            if r["omitted"]:
                lost[r["seed"]] = r["omitted"]
    assert set(lost) == {181306, 182011, 182012, 182020}
    assert lost[182012] == pytest.approx(.3727979229686203)


def test_first_attempt_tie_and_history_omission(data):
    for result in data["panels"].values():
        stats = result["forecasts"]
        assert stats["passed"] and min(stats["gains"]) > 0
        assert all(v == stats["first"]["roles"]["ready"] for v in stats["first"]["roles"].values())
        for key in ("repeat", "restored", "familiar"):
            r = stats[key]["roles"]
            assert r["innovation"]["horizons"][1] < .9*r["ready"]["horizons"][1]
            assert r["innovation"]["horizons"][1] < r["prior"]["horizons"][1]


def test_same_losses_after_decomposition(data):
    losses = []
    for panel in data["panels"].values():
        for r in panel["rows"]:
            v = r["play"]
            assert v["prior"]["n"] == v["ready"]["n"]
            assert v["association"]["n"] == v["innovation"]["n"]
            if v["association"]["n"] < v["ready"]["n"]:
                losses.append(r["seed"])
        assert panel["outcomes"]["innovation"]["losses"] == 2
        assert panel["outcomes"]["innovation"]["displaced"] == 0
    assert losses == [181345, 181348, 182022]


def test_unrelated_preparation_reproduces_the_only_gain(data):
    rows = data["panels"]["varied"]["rows"]
    wins = [r for r in rows if r["play"]["complete"]["n"] > r["play"]["ready"]["n"]]
    assert [r["seed"] for r in wins] == [182008]
    a = wins[0]["play"]
    assert a["complete"]["n"] == a["foreign_prior"]["strong"] == 2
    assert a["complete"]["floor"] == a["foreign_innovation"]["n"] == 0
