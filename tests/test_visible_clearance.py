"""CL1853. Public ordering, coverage and attribution checks."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.continual import visible_clearance as reader

ROOT = Path("artifacts/cl1853_visible_clearance")


def load(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def stream(gap):
    return [reader.Mark(k*32, k*32+9, 10., 10.+x if x is not None else None) for k, x in enumerate(gap)]


def test_peak_requires_confirming_frame_and_two_visible_lows():
    marks = stream([9, 1, 5, 6, 3, 1, 5, 7, 6])
    assert reader.measure(marks[:-1])["peak"] is None
    result = reader.measure(marks)
    assert (result["first"], result["second"], result["top"], result["confirmed"]) == (1, 5, 7, 8)
    assert result["peak"] > result["frame"] == 114.
    assert reader.measure(stream([9, 1, 2, 1, 3, 2]))["peak"] is None
    assert reader.measure(stream([9, 1, 5, 6, 3, None, 5, 7, 6]))["top"] == 7


def test_dropped_mark_is_unobserved_and_reordered_read_is_invalid():
    assert not reader.measure(stream([8, 1, 4, 6, 1, 6, None]))["peak"]
    marks = stream([9, 1, 2])
    with pytest.raises(ValueError):
        reader.measure(marks[::-1])
    with pytest.raises(ValueError):
        reader.measure([reader.Mark(34., 33., 8., 2.)])


def test_subframe_estimate_recovers_quadratic_and_rejects_nonmaxima():
    y = [5.-(t-.25)**2 for t in (-1., 0., 1.)]
    assert reader.vertex(*y) == pytest.approx(5.)
    with pytest.raises(ValueError):
        reader.vertex(1., 0., 2.)


def test_no_activation_or_held_scale_yields_no_observation():
    mark = dict(gate=dict(verified=False, read=.1, stamp=.08), face=[5., 8.], ball=[4., 1., 2.])
    assert not reader.observe([mark]*8)
    start = dict(mark, gate=dict(verified=True, read=.2, stamp=.19))
    assert not reader.observe([mark]*4+[start])
    assert len(reader.observe([mark]*5+[start])) == 1


def test_memory_requires_a_similar_preparation_and_uses_only_the_latest_visible_match():
    a = reader.ready([.5]*3, [1]*3)
    b = reader.ready([.51]*3, [7]*3)
    assert reader.choose("peak", a, []) == ("landing", None)
    records = [(a, dict(peak=90.)), (b, dict(peak=10.)), (a, dict(peak=None))]
    assert reader.choose("peak", a, records) == ("governed", 0)
    assert reader.choose("recent", a, records) == ("landing", 1)
    assert reader.choose("reverse", a, records) == ("landing", 0)
    assert reader.choose("peak", b, records) == ("landing", 1)
    with pytest.raises(ValueError):
        reader.choose("privileged", b, records)


@pytest.fixture(scope="module")
def check():
    import scripts.continual.table_observer  # noqa: F401
    from scripts.continual import visible_clearance_transfer
    return visible_clearance_transfer


def test_jitter_preserving_frame_order_leaves_direct_lesson_unchanged(check):
    marks = stream([9, 1, 5, 6, 3, 1, 5, 7, 6, 5, 3])
    check.screen.check_jitter(marks, reader.readings(marks), np.random.default_rng(9))


def test_actual_choices_use_only_earlier_selected_observations(check):
    key = reader.ready([.5]*3, [1]*3)
    inputs = [(key, dict(landing=dict(peak=90.), governed=dict(peak=5.)))]*3
    decisions = check.original.select(inputs, "peak")
    assert [v["action"] for v in decisions] == ["landing", "governed", "landing"]
    assert [v["source"] for v in decisions] == [None, 0, 1]
    # The unexecuted action's observation does not exist for the actor.
    restricted = [(key, {c["action"]: obs[c["action"]]}) for c, (_, obs) in zip(decisions, inputs, strict=True)]
    assert check.original.select(restricted, "peak") == decisions


def test_no_pairs_across_histories_or_over_missing_measurements(check):
    rows = [dict(group=g, optical=dict(peak=z), peak=z) for g, z in
            [(0, 5), (0, 20), (1, 40), (1, None), (1, 20)]]
    result = check.screen.changes(rows, "peak")
    assert result["all"]["n"] == result["large"]["correct"] == 1
    assert result["small"]["n"] == 0


def test_predeclared_measurement_gate_and_all_holds(check):
    data = load("screen")
    assert check.screen.gate(data["panels"], data["holds"]) == (True, True)
    assert len(data["holds"]) == 4 and len(data["desk"]) == 8
    assert len(data["rows"]) == 72
    assert check.screen.summary(data["rows"]) == data["panels"]["all"]
    assert data["panels"]["all"]["changes"]["peak"]["all"]["correct"] == 43


def test_both_rosters_are_independent_and_every_policy_is_reproducible(check):
    for name, width in (("play", 6), ("transfer", 4)):
        data = load(name)
        inputs = [(r["key"], {k: r[k]["optical"] for k in ("landing", "governed")}) for r in data["rows"]]
        choices = check.choices(inputs, width)
        assert choices == [r["choice"] for r in data["rows"]]
        for k in reader.ROLES:
            fresh = check.rollup(data["rows"], k, width)
            assert all(d["source"] is None and d["action"] == "landing"
                       for d in [c[k] for c in choices[::width]] if k != "governed")
            for key, old in data["stats"][k].items():
                assert json.loads(json.dumps(fresh[key], default=lambda x: x.tolist())) == old
    assert not check.original.passes(load("play")["stats"])


def test_trajectory_reuse_and_actual_timing_offsets(check):
    data = load("play")
    plan = load("generation")["first"]
    assert [r["ordinary_change"] for r in data["rows"]] == plan
    assert sum(j is not None for j in plan) == 22
    assert len(data["holds"]) == 4
    for row in [*data["rows"], *load("transfer")["rows"]]:
        for k in ("landing", "governed"):
            p = row[k]
            assert len(p["phases"]) == 13
            assert p["n"] == p["phases"][6] and p["floor"] == min(p["phases"])
            assert p["high"] == p["high_phases"][6] and p["strong"] == min(p["high_phases"])


def test_pin_coverage_including_public_desk_version():
    for record in ("screen", "generation", "play", "transfer"):
        for path, expected in load(record)["pins"].items():
            assert not Path(path).is_absolute()
            if ":" in path:
                assert path.startswith("aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/")
                blob = subprocess.check_output(["git", "show", path])
            else:
                blob = Path(path).read_bytes()
            assert sha256(blob).hexdigest() == expected


def test_transfer_uses_previous_b_and_switched_pairs_are_reported_separately(check):
    d = load("transfer")
    rows, marks = d["rows"], d["marks"]
    peak = d["stats"]["peak"]
    assert not d["success"] and peak["omit_restoration"] == 0
    assert peak["restoration"] == [0, 0, 0, 1, 0, 0]
    assert rows[15]["choice"]["peak"] == dict(source=2, action="governed")
    assert check.screen.changes(marks, "peak") == d["observed"]
    pairs = []
    for i, (a, b) in enumerate(zip(marks, marks[1:])):
        if a["group"] != b["group"] or None in (a["peak"], b["peak"]):
            continue
        if rows[i]["choice"]["peak"]["action"] != rows[i+1]["choice"]["peak"]["action"]:
            pairs.append((b["peak"]-a["peak"], b["optical"]["peak"]-a["optical"]["peak"]))
    assert len(pairs) == 2 and check.screen.metrics(pairs)["correct"] == 1


def test_figure_matches_signed_history_outcomes():
    from scripts.continual.visible_clearance_plot import plot
    assert (ROOT/"changes.svg").read_text(encoding="utf-8") == plot()
