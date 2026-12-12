import numpy as np
import pytest

from scripts.experimental import tt1496_table_support as study
from scripts.experimental.tt4_transfer_trial import _read


def test_segment_by_observed_direction_only():
    def tick(y, speed):
        return dict(x=[0., y, 1., 0., speed, 0.], q=[], hidden=object())

    ticks = [tick(.2, -2.), tick(-.6, -2.), dict(x=None, q=[]), tick(-1., 1.5),
             tick(-1., 1.6), tick(-.7, -2.)]
    w, = study.reversals(ticks)
    assert w["t"] == 1 and w["outgoing"] == [[3, ticks[3]["x"]]]
    assert len(w["ticks"]) == 2
    assert all(set(h) == {"x", "q"} for h in study.public(w)["ticks"])


def test_radius_at_known_plane():
    class Arm:
        def pose(self, q):
            return np.tile([0., 0., 0., 0., 1., 0.], (len(q), 1))

    # A crossing after half a frame with 30 mm horizontal and 40 mm vertical offset.
    x = [.03, .026 + 2./120, .04 + .5*9.81/120**2, 0., -2., 0.]
    w = dict(ticks=[dict(x=x, q=[0.]*5)]*3)
    assert study.radius_mm(Arm(), w, 2.) == pytest.approx(50.)
    with pytest.raises(ValueError):
        study.radius_mm(Arm(), w, 3.)


def test_reproduce_archive_support_and_overlap(tmp_path, monkeypatch):
    expected = _read(study.ROOT / "summary.json")
    monkeypatch.setattr(study, "ROOT", tmp_path)
    study.run()
    got = _read(tmp_path / "summary.json")
    assert got == expected
    assert len(set(tuple(r["key"]) for r in got["rows"])) == 890
    assert sum(len(r["cohorts"]) == 2 for r in got["rows"]) == 8
    assert got["stats"]["all"]["accepted"] == 786
    assert got["stats"]["all"]["in_bounce"] == 1
    assert got["stats"]["slow"]["in_bounce"] == 0
    assert sum("radius_mm" in r for r in got["rows"]) == 9
