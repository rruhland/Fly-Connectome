"""CL1844. Direct rate rule, matching, mechanical accounting and image comparisons."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scripts.continual import bounce_effect as motor, bounce_effect_plot as chart


def read(name):
    return json.loads(gzip.decompress((chart.ROOT/f"{name}.json.gz").read_bytes()))


def test_existing_ratio_and_stronger_revisions_leave_rate_room():
    for ratio in (.55, .71, .88):
        for role in motor.ROLES:
            assert motor.upward_cap(role, -.5, ratio, [.5]*3) == 8
    with pytest.raises(ValueError):
        motor.upward_cap("unregistered", 0., .6, [.5]*3)


def test_response_reverses_timing_without_changing_peak_cap():
    def read_cap(name, h, b):
        return motor.upward_cap(name, h, .64, [b]*3)
    for h in np.arange(-4., 5., .25):
        assert read_cap("response", h, .25) == read_cap("reverse", h, .75)
        assert read_cap("fixed", h, 0.) == read_cap("fixed", h, 1.)
        assert read_cap("response", h, -2.) == read_cap("response", h, 0.)
        assert 1 <= read_cap("response", h, .5) <= 8
    assert read_cap("response", 0., .25) == read_cap("response", -1., .75) == 1
    assert read_cap("late", -2.5, .25) == 1


def test_identical_endpoint_and_range_are_insufficient_for_equal_travel():
    def signature(values):
        return motor.signature(np.array(values)[:, None])
    nominal = signature([0, 1, 2, 3, 0])
    np.testing.assert_array_equal(nominal, signature([0, 0, 2, 3, 0]))
    assert not np.array_equal(nominal, signature([0, 2, 1, 3, 0]))
    assert not np.array_equal(nominal, signature([0, 1, 2, 3, 1]))


def test_screen_reconstructs_the_stop_and_all_groups():
    data = read("results")
    assert len(data["rows"]) == 72
    combined = motor.summarize(data["rows"])
    exact = motor.contrast(data["rows"], "response", "ordinary")["exact"]
    assert exact["n"] == len(exact["seeds"]) == 28
    assert len(combined["ordinary"]["groups"]) == 14
    for role, totals in combined.items():
        assert json.loads(json.dumps(totals, default=lambda x: x.tolist())) == data["combined"][role]
    assert motor.decision(data["panels"], combined, exact) == data["decision"]
    assert data["decision"] == dict(route="stop", response_beats_controls=False)
    losses = [r["seed"] for r in data["rows"] if r["trials"]["response"]["n"] < r["trials"]["ordinary"]["n"]]
    assert losses == [182007]


def test_declared_stopping_conditions_prevent_weak_advancement():
    data = read("results")
    totals = data["combined"]
    trial = totals["response"]
    trial.update(n=115, omit=3, strong=100)
    panels = {"example": totals}
    assert motor.decision(panels, totals, dict(n=0))["route"] == "pilot"
    trial["measured"]["rapid"] += 1
    exact = dict(n=8, seeds=list(range(8)), median_change=[0, 0, 0, 3])
    assert motor.decision(panels, totals, exact)["route"] == "mechanism"
    trial["displaced"] = 1
    assert motor.decision(panels, totals, exact)["route"] == "stop"


@pytest.fixture(scope="module")
def analysis():
    # Preload the historical player before its analysis adapters under pytest.
    import scripts.continual.table_observer  # noqa: F401
    from scripts.continual import bounce_effect_visibility
    return bounce_effect_visibility


def test_exposure_average_respects_bounds_and_nonuniform_time(analysis):
    mean = analysis.audit.window_mean
    path = np.array([[1., 2.], [1.5, 4.], [3., 1.], [0., 0.]])
    assert mean(path, 1.25, 2.) == pytest.approx(3.5)
    assert mean(path, 1.5, 1.5) == 4.
    with pytest.raises(ValueError):
        mean(path, 1., 3.01)


def test_causal_rate_gate_only_changes_spare_features(analysis):
    control = analysis.audit.screen.controls
    x = np.zeros((4, 35))
    x[:, :2] = [4., .04]
    x[:, 5::11] = .3
    frames = [dict(choice=dict(originalH=2-i, ratio=r)) for i, r in enumerate((.55, .62, .62, .75))]
    z = control(dict(landing=x, frames=frames))
    np.testing.assert_array_equal(z[0], x)
    np.testing.assert_array_equal(z[:, :2], control(dict(landing=x[:2], frames=frames[:2])))
    for k in (0, 3):
        np.testing.assert_array_equal(z[:, k], np.tile(x[k], (len(z), 1)))
    np.testing.assert_array_equal(z[:, :, :2], np.broadcast_to(x[:, :2], z[:, :, :2].shape))


def test_rebound_accounting_and_coverage(analysis):
    audit = read("audit")
    fresh = analysis.audit.exposure_stats(audit["rows"])
    assert audit["timing"] == json.loads(json.dumps(fresh, default=lambda x: x.tolist()))
    for row in audit["rows"]:
        assert len(row["offsets"]) == 13
        for offset in row["offsets"]:
            for record in offset.values():
                if record is not None:
                    assert record["departure"] == pytest.approx(record["incoming_term"]+record["blade_term"])
    assert audit["contrasts"]["ordinary"]["height"]["always_down"] == len(audit["rows"]) == 28


def test_paired_visibility_and_control_coverage(analysis):
    data = read("visibility")
    for k, stats in data["panels"].items():
        rows = [r for r in data["rows"] if r["panel"] == k]
        assert stats == analysis.compare(rows)
        assert stats["peak"]["n"] == stats["eligible"]
        assert stats["aligned"]["n"] == stats["shifted"]["n"]
        assert stats["aligned"]["mae"] < stats["aligned"]["zero_mae"] < stats["shifted"]["mae"]


def test_unmatched_or_mistimed_exposure_cannot_form_a_pair(analysis):
    frame = dict(stamp=.6, read=.63, gap=[2., 3.], lo=.52, hi=.55, apparent=5.)
    assert not analysis.match([frame], [dict(frame, stamp=.62)])
    with pytest.raises(AssertionError):
        analysis.match([frame], [dict(frame, lo=.51)])


def test_all_inputs_are_pinned_and_chart_regenerates():
    for name in ("results", "audit", "visibility"):
        for key, value in read(name)["pins"].items():
            assert not Path(key).is_absolute()
            assert sha256(Path(key).read_bytes()).hexdigest() == value
    svg = chart.plot(read("audit"), read("visibility"))
    assert svg == (chart.ROOT/"clearance.svg").read_text()
    assert ET.fromstring(svg).tag.endswith("svg")
