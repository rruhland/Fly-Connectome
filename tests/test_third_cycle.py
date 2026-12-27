import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import third_cycle as envelope, third_cycle_grade as grade
from scripts.continual import third_cycle_response as additive, third_cycle_distill as motor
from scripts.continual import third_cycle_pick as pick


def read(name):
    return json.loads(gzip.decompress((pick.ROOT/name).read_bytes()))


def test_suppress_only_positive_recovery():
    weights = envelope.MEAN[None]
    v = envelope.rates(30, 7., weights)
    cut = envelope.extrema(7., weights)[:,1:2]
    expected = np.where(np.arange(30)[None,:,None] > cut, np.minimum(0., v), v)
    np.testing.assert_array_equal(expected, envelope.rates(30, 7., weights, True))
    np.testing.assert_allclose(v[:,-5:], 0., atol=1.e-10)
    with pytest.raises(ValueError):
        envelope.rates(30, 7., -weights)


def test_protect_unavailable_revision_and_stale_limits():
    frames = [dict(effect=dict(n=int(j>=6))) for j in range(25)]
    x = np.arange(25*35, dtype=float).reshape(25, 35)
    assert additive.available(frames, 1) == 6 and additive.available(frames, 2) == 25
    for mod in (additive, motor):
        w = np.ones((1, 2*mod.N))
        y = mod.apply(x, 6., 6, w)[0]
        np.testing.assert_array_equal(y[:6], x[:6])
        np.testing.assert_array_equal(y[:,:2], x[:,:2])
        np.testing.assert_array_equal(mod.apply(x, 6., 25, w)[0], x)
        assert not np.array_equal(y[6:], x[6:])
    np.testing.assert_array_equal(envelope.requests(x, 7., envelope.MEAN[None], 6)[0,:6], x[:6])


def test_selection_practice_only():
    shared = read("shared.json.gz")
    selected = pick.select(shared["fits"])
    assert selected["count"] == json.loads(pick.PICK.read_bytes())["count"] == 1
    fitted = read("distill.json.gz")
    for j, name in enumerate(("mixed", "damping")):
        assert fitted["picks"][name] == fitted["w"][np.argmax(fitted["values"][j][0])]


def test_hindsight_does_not_establish_universal_feasibility():
    d = read("results.json.gz")
    assert len(d["rows"]) == 48
    for law, group in d["report"].items():
        for mode, counts in group.items():
            chosen = [r[mode] for r in d["rows"] if r["law"] == law]
            robust = [v for v in chosen if v["best"]["floor"] >= 3]
            assert len(robust) == counts["robust"]
            assert sum(len(v["witnesses"]) for v in chosen) == sum(len(v["erased"]) for v in robust)
            assert counts["protected"][2] == 0
    assert d["report"]["speed"]["revision"]["later"]["robust"] == 10
    assert d["report"]["constant"]["activation"]["best"]["vs_base"]["reach"][2] == 1


def test_displaced_second_cannot_hide_behind_a_new_third():
    d = grade.changes([2, 2], [3, 1])
    assert d["n"] == 4 and d["lost"][1] == d["gained"][2] == 1
    with pytest.raises(ValueError):
        grade.changes([1], [1, 2])
    summary = read("distilled_scores.json.gz")["report"]["later"]["mixed"]
    assert summary["reach"][:3] == [16, 9, 5]
    assert summary["displaced"][:2] == [0, 4]
    assert summary["shared"][:3] == [32, 30, 28]
    assert summary["separate"][:3] == [34, 34, 28]


def test_repair_does_not_drop_a_failed_case():
    target = read("distilled_scores.json.gz")
    expected = {v["seed"] for v in target["rows"] if v["mixed"]["floor"] >= 3}
    panel = read("repair.json.gz")
    assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p, h in panel["pins"].items())
    assert {v["seed"] for v in panel["rows"]} == expected and len(expected) == 14
    for v in panel["rows"]:
        for key, flags in v["flags"].items():
            np.testing.assert_array_equal(np.any([t[key] for t in v["trials"]], axis=0), flags)
            assert sorted(flags, reverse=True) == flags


def test_brake_keeps_exact_unbraked_reference():
    old = {v["seed"]:v for v in read("repair.json.gz")["rows"]}
    trials = read("braking.json.gz")["rows"]
    assert len(trials) == len(old)
    for v in trials:
        row = old[v["seed"]]
        assert v["floor"][:len(row["trials"])] == [t["floor"] for t in row["trials"]]
        assert v["strong"][:len(row["trials"])] == [t["strong"] for t in row["trials"]]
        for role in ("base", "rehearsal"):
            assert all((not a) or b for a, b in zip(row["flags"][role], v["flags"][role], strict=True))
    assert np.sum([r["flags"]["rehearsal"] for r in trials], axis=0).tolist() == [14, 6, 1, 0, 0]
