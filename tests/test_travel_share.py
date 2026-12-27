import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import travel_share as actor, travel_share_score as score


def read(name):
    return json.loads(gzip.decompress((score.ROOT/name).read_bytes()))


def test_only_lifting_and_selected_joints_are_modulated():
    u = np.zeros(actor.SELECT.shape)
    d = np.broadcast_to([2., -7., 0.], u.shape)
    out = actor.requests(np.zeros(3), u, d)
    np.testing.assert_array_equal(out[~actor.SELECT], d[~actor.SELECT])
    np.testing.assert_array_equal(out[:, [0, 2]], d[:, [0, 2]])
    assert out[actor.ROLES.index("share_EW"), 1] == -4
    assert out[actor.ROLES.index("assist_EW"), 1] == -7
    with pytest.raises(ValueError):
        actor.requests(np.zeros(3), u, d*2)


def test_release_follows_other_joint_excursion_and_both_position_limits():
    u = np.zeros(actor.SELECT.shape)
    d = np.full_like(u, -7.)
    j = actor.ROLES.index("share_EW")
    for origin, lower in ((-10., -34.), (10., -24.)):
        for room, desired in ((21., -4.), (14., -6.), (6., -8.)):
            u[j] = [lower+room, -12, 0]
            rates = actor.requests(np.full(3, origin), u, d)
            np.testing.assert_array_equal(rates[j], [-7., desired, desired])
            np.testing.assert_array_equal(rates[actor.ROLES.index("limit_EW")], [-7., -4., -4.])


def test_shared_requires_feasibility_on_both_laws():
    scores = [[[1, 2], [1, 2]]]
    eligible = [[[True, True], [True, False]]]
    v = score.best(scores, eligible)
    assert (v["shared"], v["separate"]) == (2, 3)
    with pytest.raises(ValueError):
        score.best(scores, [[[False, True], [True, True]]])


def test_new_grade_and_motion_limits_are_cumulative():
    d = read("results.json.gz")
    assert len(d["holds"]) == 4
    raw = json.loads(score.SUMMARY.read_bytes())
    for mode, expected in (("carry", 62), ("fixed", 64)):
        summary = score.audit(d["rows"], mode)
        assert json.loads(json.dumps(summary, default=lambda v:v.tolist())) == raw[mode]
        for family in summary["options"].values():
            a = np.asarray([[v["separate"], v["shared"]] for v in family.values()])
            assert (a[:,0] >= a[:,1]).all() and (np.diff(a, axis=0) <= 0).all()
        assert summary["options"]["share"]["tail"]["shared"] == expected


def test_selected_changes_and_both_laws_reimplemented():
    rows = read("results.json.gz")["rows"]
    changes = {v["i"] for v in rows if v["carry"]["base"]["grades"][0][6]
               != v["carry"]["share_EW"]["grades"][0][6]}
    data = read("responsive.json.gz")
    assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p, h in data["pins"].items())
    pairs = data["rows"][:10]
    assert {(v["i"], v["law"]) for v in pairs} == {(i, law) for i in changes | {18}
                                                    for law in ("constant", "speed")}
    for v in pairs:
        assert v["first"] < v["optical"]
        assert v["own"]["grades"] == v["fixed_images"]
        assert score.feasible(v["base"], v["own"]).tolist() == v["eligible"]
    assert len(data["rows"]) == 12 and all(v["first"] is None for v in data["rows"][10:])
    assert [sum(v[k]["grades"][0][6] for v in pairs) for k in ("base", "own")] == [12, 14]
    assert not any(v["eligible"][3] and v["own"]["grades"][0][6] > v["base"]["grades"][0][6] for v in pairs)
