"""CL2072. No alternative search, distinct flight groups and stress sensitivities."""
from types import SimpleNamespace
import gzip
import json
import sys

import numpy as np
import pytest

from scripts.continual import rival_arc72 as actor, rival_arc72_score as report


def event(radius=.078, height=.98):
    jac = np.zeros((6, 5))
    jac[0, 0] = jac[1, 1] = jac[2, 2] = .25
    jac[3, 3] = jac[5, 4] = 1.
    return 30.55, np.array([0., 0., radius]), np.array([0., 1., 0.]), jac, height, 2.


def test_motion_protects_contact_and_steers_separately():
    meet = event()
    rim = actor.request(meet, "rim")
    lift = actor.request(meet, "lift")
    both = actor.request(meet, "both")
    assert rim[2] > 0. and lift[4] > 0. and not rim[4] and not lift[2]
    np.testing.assert_allclose(both, rim+lift)
    np.testing.assert_array_equal(actor.request(meet, "reverse"), -both)
    np.testing.assert_array_equal(actor.request(event(.025, 1.2), "both"), 0.)
    with pytest.raises(ValueError):
        actor.request(meet, "choose")


def test_single_pulse_is_smooth_and_causal():
    start = np.zeros((46, 5))
    rate = np.full(5, .087)
    new = actor.revise(start, rate, 16, event(), "both")
    assert not np.any(new[:16]) and not np.any(new[30:])
    np.testing.assert_allclose(rate*new.sum(0), actor.request(event(), "both"))
    assert np.max(abs(new[16])) < np.max(abs(new[21]))
    assert np.max(abs(new)) <= .8
    assert actor.revise(start, rate, 29, event(), "both") is start
    assert actor.revise(start, rate, 15, None, "both") is start


def test_unobserved_drive_is_held():
    a = SimpleNamespace(branch="high_rear", drive=np.zeros((46, 5)), forehand=None)
    a.arm = SimpleNamespace(ref=np.zeros(5), limits=np.array([[.086]*5, [-1.]*5, [1.]*5]))
    drive = actor.Drive(a, (None, None, np.zeros((5, 8))))
    for _ in range(55):
        np.testing.assert_array_equal(drive.issue(None), 0.)
    assert drive.updated is None


def test_repeated_flights_are_excluded_and_launch_omission_is_grouped():
    def row(panel, leg, flight):
        return dict(index=[4, 0, leg], panel=panel, flight=flight, roles=dict(stock="a", both="b"),
                    results=dict(a=dict(checks=[[1, 0]]*7), b=dict(checks=[[1, 1]]*7)))
    rows = [row("next", 5, "a"), row("high", 5, "a"), row("settle", 6, "b")]
    new = report.unique(rows)
    assert new == [rows[0], rows[2]]
    assert report.unique(rows, {"a"}) == [rows[2]]
    measured = report.paired(new, "both", "stock")
    assert measured["net"] == [2, 14, 2, 0]
    assert measured["no_best_launch"] == [0, 0, 0, 0]
    assert measured["no_best_panel"] == [1, 7, 1, 0]


def test_no_simulator_import_required():
    import subprocess
    subprocess.run([sys.executable, "-c", "import sys; from scripts.continual import "
                    "rival_arc72, rival_arc72_score; assert 'mujoco' not in sys.modules"], check=True)


def test_archival_summary_and_bounds():
    root = report.ROOT
    result = json.loads((root/"summary.json").read_bytes())
    seen = set()
    pooled = []
    for stage in ("development", "additional"):
        with gzip.open(root/f"{stage}.json.gz") as stream:
            data = json.load(stream)
        assert report.pins(data["pins"]) == data["pins"]
        rows = report.examples(data["panels"])
        clean = report.unique(rows, seen)
        pooled.extend(clean)
        assert len(data["grades"]) == 7
        for key, source in (("all", rows), ("distinct", clean)):
            measured = report.score(source)
            assert measured == result["panels"][stage][key]
            assert report.gate(measured) == result["checks"][stage][key]
        for r in rows:
            for role in actor.ROLES:
                y = report.value(r, role)
                assert all(not win or touch for touch, win in y["checks"])
                if role in report.REFERENCE:
                    assert np.max(abs(np.array(y["tape"]))) <= .8
        seen.update(r["flight"] for r in rows)
    combined = report.score(pooled)
    assert combined == result["distinct_combined"]
    assert combined["count"] == 138
    assert combined["comparisons"]["stock"]["net"] == [10, 51, 10, 5]
    assert not combined["comparisons"]["stock"]["lost"]
    assert combined["comparisons"]["hold"]["net"] == [4, 7, -1, 0]
    assert not combined["comparisons"]["hold"]["lost"]


def test_held_and_original_reproduce_prior_three_heights():
    from scripts.continual import rival_rise68_score as prior
    with gzip.open(report.ROOT/"development.json.gz") as stream:
        now = json.load(stream)["panels"]
    for source in ("trials", "transfer"):
        for panel, group in prior.read(source+".json.gz")["panels"].items():
            for a, b in zip(group["rows"], now[panel], strict=True):
                assert a["index"] == b["index"]
                for role in ("stock", "hold"):
                    first, second = prior.output(a, role), report.value(b, role)
                    assert [[g["hit"], g["win"]] for g in first["grades"]] == second["checks"][:3]
