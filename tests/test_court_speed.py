"""CL1989. Audit timing exclusions and native proof identities without a simulator."""
from copy import deepcopy
import gzip
import json

import pytest

from scripts.continual import court_speed_bench as bench


def read(file):
    return json.loads(gzip.decompress(file.read_bytes()))


def test_host_timing_excluded():
    archive = read(bench.SOURCE/"high-0.json.gz")
    modified = deepcopy(archive)
    modified["cpu"] += 1.
    modified["game"]["overhead"][0][0] += 1.
    modified["game"]["points"][0]["times"][0][0] += 1
    assert bench.identity(archive) == bench.identity(modified)


@pytest.mark.parametrize("field", ["actions", "obs", "events", "placements", "closing_count",
                                   "before", "after", "absent", "samples", "trials", "requests"])
def test_changes_rejected(field):
    archive = read(bench.SOURCE/"high-0.json.gz")
    modified = deepcopy(archive)
    for record in (modified, modified["game"], modified["game"]["points"][0]):
        if field in record:
            record[field] = None
            break
    assert bench.identity(archive) != bench.identity(modified)


def test_signed_zero_and_single_bit_change_rejected():
    archive = read(bench.SOURCE/"high-0.json.gz")
    modified = deepcopy(archive)
    action = modified["game"]["points"][0]["actions"][0]
    assert action[-1] == 0.
    action[-1] = -0.
    assert bench.identity(archive) != bench.identity(modified)
    action[-1] = 5e-324
    assert bench.identity(archive) != bench.identity(modified)


@pytest.mark.parametrize("n", [0, 1, 8])
def test_contact_count_values_and_order(n):
    mujoco = pytest.importorskip("mujoco")
    if mujoco.__version__ != "3.17.0":
        pytest.skip("Reviewed MuJoCo build required")
    from scripts.continual import court_speed_probe as probe

    model, data = probe.contacts(n)
    expected = probe.snapshot(data)
    native = type(data.contact)
    with pytest.raises(ValueError, match="force cleanup"):
        with probe.enabled():
            assert probe.snapshot(data) == expected
            with pytest.raises(RuntimeError):
                with probe.enabled():
                    pytest.fail("Nested patch replaced an active iterator")
            raise ValueError("force cleanup")
    assert not hasattr(native, "__iter__")
    assert probe.snapshot(data) == expected


def test_iteration_uses_only_valid_indices():
    from scripts.continual import court_speed

    class Checked(list):
        def __getitem__(self, i):
            assert 0 <= i < len(self)
            return super().__getitem__(i)

    items = Checked([1, 2, 3])
    it = court_speed._contacts(items)
    assert next(it) == 1
    del items[1:]
    assert list(it) == []


@pytest.mark.parametrize(("i", "opening", "score"), [(1, "no_playable_feed", 0), (3, "opponent_miss", 6)])
def test_early_stop_and_carry(i, opening, score):
    game = read(bench.SOURCE/f"high-{i}.json.gz")
    assert len(game["game"]["points"]) == 2
    points = game["game"]["points"]
    assert [p["reason"] for p in points] == [opening, "arm_fault"]
    assert points[1]["opening_count"] == points[0]["closing_count"] == score
    assert game["before"] == read(bench.SOURCE/f"high-{i-1}.json.gz")["after"]


def test_pooled_comparison_uses_total_cpu():
    from scripts.continual import court_speed_report as report

    runs = [{"rows": [dict(cpu=c, wall=2*c)]} for c in [10., 1., 10., 12.]]
    assert report.pooled(runs)["cpu"]["ratio"] == 2.
    with pytest.raises(ValueError):
        report.pooled(runs[:-1])


def test_early_stand_collision_and_fallback():
    from types import SimpleNamespace
    from shutil import which
    from scripts.continual import court_speed_probe as probe, court_speed_loops as loops

    mujoco = pytest.importorskip("mujoco")
    if mujoco.__version__ != "3.17.0" or which("c++") is None:
        pytest.skip("Reviewed MuJoCo build and compiler required")
    from scripts.experimental import tt1220_clamp_guard as fixture

    model, data = probe.contacts(1)
    obj = SimpleNamespace(model=model, data=data, dt=model.opt.timestep, fixed={0})
    args = [0., 0., .025], [0., 0., -1.], [0., 1., 0.], .01
    original = fixture.Guard.collision
    expected = original(obj, *args)
    assert expected is not None
    with loops.enabled(audit=True) as counts:
        assert fixture.Guard.collision(obj, *args) == expected
        assert counts["stand_checked"] == counts["intersections"] == 1
        obj.fixed = set()
        assert fixture.Guard.collision(obj, *args) is None
        assert counts["original_stand"] == 1
    assert fixture.Guard.collision is original


def test_archived_matches_and_replays():
    from scripts.continual import court_speed_report as report

    results = report.summary()
    assert results == report.load(bench.ROOT/"summary.json")
    high = results["confirmation"]
    assert high["play"]["games"] == 24
    assert high["play"]["score"] == 151
    assert high["stock"]["records"] == high["loops"]["records"]
    for name in ("play", "replay", "native"):
        costs = results[name]["cpu"]
        assert costs["ratio"] == sum(costs["stock"]) / sum(costs["candidate"])
    assert results["target_met"]["native"] == (results["native"]["cpu"]["ratio"] >= 1.5)
