from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import rival_fresh_score as grade, rival_fresh_rebuild as enrollment
from scripts.continual.rival_fresh_score import study, expansion


def report():
    return json.loads(grade.REPORT.read_bytes())


def test_readonly_sources_and_preplay_rules():
    with pytest.raises(FileExistsError):
        enrollment.rebuild()
    deck = json.loads(study.DECK.read_bytes())["deck"]
    study.check(deck)
    start = {str(r["id"]) for r in deck["assessment"]}
    back = {str(k) for k in deck["continuation_ids"]}
    assert start == set(deck["shots"]) and len(start) == 24 and len(back) == 16
    assert not start & back
    assert start | back == set(deck["fingerprints"])
    for path in study.ROOT.parent.glob("tt24*_cl*_roster/allocation.json"):
        if path == study.DECK:
            continue
        other = json.loads(path.read_bytes())["deck"]["fingerprints"]
        assert set(deck["fingerprints"].values()).isdisjoint(other.values())
        assert set(deck["fingerprints"]).isdisjoint(other)
    bad = deepcopy(deck)
    bad["assessment"][1] = bad["assessment"][0]
    with pytest.raises(AssertionError):
        study.check(bad)


def test_single_expansion_applied_to_bounds_only():
    bounds = np.array(json.loads(expansion.RANGES.read_bytes())["limits"])
    fresh = expansion.broader(bounds)
    np.testing.assert_allclose(fresh[1]-fresh[0], 1.10*(bounds[1]-bounds[0]))
    np.testing.assert_allclose(fresh.sum(0), bounds.sum(0), atol=1.e-12)
    with pytest.raises(ValueError):
        expansion.broader(bounds.T)
    with pytest.raises(ValueError):
        expansion.broader(bounds[::-1])
    selected = grade.selection(set())
    assert selected == report()["choice"]
    assert (selected["old"], selected["eligible"], selected["expanded"]) == (19, 859, 24)
    assert sum(selected["fields"].values()) == 24


def test_keep_all_starts_and_memory_continuity():
    with pytest.raises(ValueError):
        with study.court("unit"):
            pass
    data = report()
    replay = {}
    for role in study.ROLES:
        series = []
        for i in range(24):
            saved = grade.job.read(study.ROOT/f"{role}-{i}.json.gz")
            assert saved["i"] == i and saved["role"] == role
            if i:
                assert saved["before"] == last
            last = saved["after"]
            if role == "frozen":
                assert saved["before"] == last
            g = saved["game"]
            assert g["complete"] and g["points"][-1]["reason"] == "arm_fault"
            count = 0
            for p in g["points"]:
                assert p["opening_count"] == count
                count += sum(v["near_landed"] for v in p["placements"]["delivered"])
                assert p["closing_count"] == count
            assert g["returns"] == count
            series.append(g)
        expected = data["panels"][role]
        assert [g["returns"] for g in series] == expected["data"]["scores"]
        assert [grade.activations(g) for g in series] == expected["triggers"]
        replay[role] = series
    paired = grade.compare(replay["carry"], replay["frozen"])
    assert paired == data["paired"]
    assert [r["delta"] for r in paired["rows"] if r["delta"]] == [2, 5]
    assert paired["saved"] == 2 and paired["lost"] == 0


@pytest.mark.parametrize("role", study.ROLES)
def test_witness_and_early_cutoff(role):
    expected = report()["panels"][role]
    found, _ = grade.shadow.checked(study.ROOT/f"clearance-{role}.json", 24, set())
    assert found == expected["clearance"]
    assert found["games_affected"] == 1 and found["overlaps"][0]["score_at_start"] == 9
    assert found["native"]["scores"] == expected["data"]["scores"]
    assert found["native"]["median"] == found["before_first"]["median"]
    assert found["native"]["total"]-found["before_first"]["total"] == 10


def test_forward_requirements_do_not_follow_from_carry_effect():
    data = report()
    a, b = (data["panels"][r]["data"] for r in study.ROLES)
    assert grade.grade(a, b, data["paired"], 1, 0) == data["checks"]
    assert data["checks"] == dict(target=False, intermediate=False, carries=True)
    high = dict(a, median=31, max=100, above_two=22)
    for overlap, unsupported in ((1, 0), (0, 1), (0, 0)):
        result = grade.grade(high, b, data["paired"], overlap, unsupported)
        assert result["target"] == (not overlap and not unsupported)
    assert not grade.grade(high, b, {"trim": 0}, 0, 0)["carries"]
