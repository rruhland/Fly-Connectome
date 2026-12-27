from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from scripts.continual.departure_direction import Mark, decisions, envelope, slopes, TILT
from scripts.continual.departure_direction_score import compare, OUT


def point(i, y, z=0., up=True):
    return Mark(i, .04*i, .04*i+.010, y, z, up)


def test_interval_matches_analytic_extrema_and_horizontal_reflection():
    a, b = point(0, -5., -7.), point(1, 15., 13.)
    uncertainty = 4.+TILT*24.
    expected = (20.-uncertainty)/.046, (20.+uncertainty)/.034
    assert slopes([a, b]) == pytest.approx(expected)
    flipped = [replace(m, y=-m.y) for m in (a, b)]
    assert slopes(flipped) == pytest.approx([-expected[1], -expected[0]])
    assert slopes([a, b], tilt=0., pixels=0., eps=0.) == pytest.approx([500., 500.])
    assert envelope([a, b])[1] > expected[1]*1.2


def test_multi_mark_shear_can_be_resolved_but_model_mismatch_abstains():
    marks = [point(0, 0.), point(1, 7., 30.), point(2, 11., 30.)]
    assert slopes(marks, eps=0., pixels=0.) == pytest.approx([100., 100.])
    assert envelope(marks[:2])[0] < 0
    assert dict(decisions(marks))["stable"]["slot"] == 2
    assert envelope(marks + [point(3, -50.)]) is None


def test_decisions_are_streamed_on_read_and_stop_on_gap_or_descent():
    def stream():
        yield point(0, 100., up=False)
        yield point(1, 0.)
        yield point(2, 2.)
        raise AssertionError("Cannot use later data")
    name, call = next(decisions(stream()))
    assert name == "two" and call["read"] == pytest.approx(.09)
    assert call["start"] == 1 and call["speed"] == pytest.approx(50.)
    marks = [point(1, 0.), point(2, 2., up=False), point(3, 11.)]
    assert list(dict(decisions(marks))) == ["two"]
    assert list(dict(decisions([point(0, 0.), point(1, 2.), point(4, 16.)]))) == ["two"]
    with pytest.raises(ValueError):
        list(decisions([point(1, 0.), point(1, 1.)]))
    with pytest.raises(ValueError):
        replace(point(1, 0.), read=.039)


def test_recorded_reissue_and_public_desk_denominators():
    result = json.loads(gzip.decompress(OUT.read_bytes()))
    for path, digest in result["pins"].items():
        if ":" not in path:
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    rows = result["assignments"]
    assert len(rows) == 44 and len({r["seed"] for r in rows}) == 12
    for name in ("two", "three", "stable"):
        assert compare(rows, "native", name) == result["summary"]["reissues"]["native"][name]
    stable = compare(rows, "native", "stable")
    assert (stable["correct"], stable["distinct"], stable["floor_reaches"]) == (6, 2, 0)
    assert result["summary"]["all"]["native"]["two"]["changed"] == 16
    assert not any(f["views"]["native"] for panel in result["films"].values()
                   for f in panel if f["level"] is None)
    desk = result["desk"]
    assert len(desk) == 8 and all(d["views"]["relative"]["two"]["speed"] > 0 for d in desk)
    assert sum(d["after"][1] > 0 for d in desk) == 6
    assert sum(d["views"]["relative"]["two"]["leads"][1] >= 100 for d in desk) == 3
