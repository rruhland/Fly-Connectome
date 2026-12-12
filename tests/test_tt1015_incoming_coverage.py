"""Regression checks for the actual pre-touch coverage and extra physical proposal."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from scripts.experimental import tt1015_incoming_coverage as reach
from scripts.experimental import tt1016_second_option as trial
from scripts.experimental import tt1017_supply_report as report
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_stop_before_contact_and_detect_changed_flight():
    assert list(reach.paths([])) == []
    point = _read(trial.stock.ROOT / "early-00.json.gz")["points"][0]
    arrivals = list(reach.incoming(point))
    for r, (path, dx, dv) in zip(arrivals, reach.paths(arrivals), strict=True):
        assert dx < 1e-12
        assert dv is None or dv < 1e-12
        assert path[-1, 0] == pytest.approx(r["stop"]["time"] - r["leave"] - reach.DT)
    changed = deepcopy(arrivals)
    changed[0]["start"]["velocity"][2] += .02
    with pytest.raises(ValueError, match="did not reproduce"):
        list(reach.paths(changed))


def test_one_ball_cannot_fill_multiple_cells():
    a, b, c = (1, 19), (2, 19), (3, 19)
    assert reach.match([{a, b}, {a, b}, {a}], {a, b, c}) == 2
    assert reach.match([{a, b, c}], {a, b, c}) == 1
    assert reach.match([{a, b}, {a}, {c}], {a, b}) == 2


def test_occupancy_handles_misses_and_matches_enumeration():
    keys = [(1, 19), (2, 19), (2, 19), None]
    out = report.occupancy(keys, 2)
    exact = [len(set(pair) - {None}) for pair in combinations(keys, 2)]
    assert out["expected_unique"] == pytest.approx(np.mean(exact))
    assert out["measured"] == 3 and out["repeats"] == 1
    assert out["pairs_same_fraction"] == pytest.approx(1/3)
    assert report.crossing(np.array([[0, 0, -1.2], [.1, 0, -1.3]])) is None


def test_historical_coverage():
    summary = _read(reach.ROOT / "summary.json")
    assert all(_hash(Path(f)) == sha for f, sha in summary["pins"].items())
    assert summary["ledger_sha256"] == _hash(reach.ROOT / "witnesses.json.gz")
    totals = summary["totals"]
    for k, expected in {"standard": (2978, 2930, 2923, 31, 31), "mixed": (266, 218, 217, 40, 45)}.items():
        t = totals[k]
        assert (t["deliveries"], t["paid"], t["answered"], t["actual"]["offered"],
                t["timed_or_actual_bound"]) == expected
        assert t["max_position_error_m"] < 1e-12
        assert t["max_velocity_error_mps"] < 1e-12
    assert totals["mixed"]["no_reach_evidence"] == 1


def test_second_portfolio_is_independent_and_preserves_first_draw():
    plan = _read(trial.PLAN)
    other = _read(trial.stock.PLAN)
    assert plan["deck"] == other["deck"] and plan["start"] == other["start"]
    assert all(_hash(Path(f)) == sha for f, sha in plan["pins"].items())
    for card in plan["deck"]["assessment"]:
        for leg in range(6):
            old = trial.ORIGINAL(card, leg)
            new = trial.portfolio(card, leg)
            if trial.P.family(card, leg) == "ordinary":
                assert old == new
                continue
            assert old[:-1] == new[:-2] and old[-1]["target"] == new[-1]["target"]
            assert new[-2]["sector"] != trial.P.family(card, leg)
            assert new[-2]["sector"] in trial.SECTORS
            assert new == trial.portfolio(card, leg)


def test_all_deliveries_retained():
    result = _read(report.ROOT / "summary.json")
    assert all(_hash(Path(f)) == sha for f, sha in result["pins"].items())
    ledger = _read(report.ROOT / "deliveries.json.gz")
    assert result["ledger"] == _hash(report.ROOT / "deliveries.json.gz")
    for role, module in report.ROLES.items():
        s = result["roles"][role]
        assert len(s["scores"]) == 24
        assert sum(s["scores"]) + 24 == len(ledger[role])
        assert s["total"]["answered"] == sum(r["answered"] for r in ledger[role])
        assert s["stats"]["scores"] == s["scores"]
        assert s["total"]["paid"] == sum(s["scores"])
        files = _read(module.ROOT / "early.json")["files"]
        assert files == [_hash(module.ROOT / f"early-{i:02}.json.gz") for i in range(24)]
    assert result["passes"] == all(result["gates"].values())


def test_unanswered_feed_reissues_are_conditional_and_exact():
    from scripts.experimental import tt1018_unanswered as replay

    plan = _read(replay.ROOT / "protocol.json")
    summary = _read(replay.ROOT / "summary.json")
    assert summary["raw"] == _hash(replay.ROOT / "raw.json.gz")
    assert summary["protocol"] == _hash(replay.ROOT / "protocol.json")
    assert all(_hash(Path(f)) == sha for f, sha in plan["pins"].items())
    raw = _read(replay.ROOT / "raw.json.gz")
    old = [pt for i in trial.INDICES for pt in _read(trial.ROOT / f"early-{i:02}.json.gz")["points"]
           if pt["reason"] == "opponent_miss"]
    assert plan["cases"] == [[4588, 1], [6144, 10]]
    assert [r["delivered"] for r in raw] == [True, False]
    for r, p in zip(raw, old, strict=True):
        idx = p["events"].index(r["award"])
        assert r["events"][:idx+1] == p["events"][:idx+1]
        n = r["prefix_controls"]
        assert r["actions"][:n] == p["actions"][:n]
        assert all(not any(cmd) for cmd in r["actions"][n:])
        if r["delivered"]:
            q = r["placements"]["requested"][r["leg"]]
            d = r["placements"]["delivered"][r["leg"]]
            assert q["defensive"] and q["commit_time_s"] < d["far_contact"]["time"]
            assert r["support"]["state"][1] > .3
        else:
            assert r["support"] is None
            assert [s["windows"] for s in r["attempts"]] == [0, 0, 0]
