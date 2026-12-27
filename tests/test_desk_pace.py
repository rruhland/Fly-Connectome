"""Desk 65 measurement and phase checks at fixed observation boundaries."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import desk_pace as study
from scripts.continual import desk_pace_delivery as delivery
from scripts.continual import desk_pace_phase as phase


def saved(file):
    path = study.ROOT/file
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    for name, digest in data["pins"].items():
        if name == study.DESK:
            assert study.load()[1] == digest
        else:
            assert sha256(Path(name).read_bytes()).hexdigest() == digest
    return data


def test_fits_match_the_original_pace_and_two_mark_controls():
    from scripts.continual import exposure_pace, setup_lesson
    for points in study.load()[0].values():
        src = study.prefix(points)
        pred = study.issue(src)
        pace = exposure_pace.Pace()
        for p in src:
            pace.add(dict(t=p.stamp*.001, vz=0.))
        assert pred["period"] == pytest.approx(pace.period()*1000)
        for fixed, key in ((False, "local"), (True, "fixed")):
            np.testing.assert_allclose(pred[key], pace.times(fixed)[-3:]*1000, atol=1e-10, rtol=0)
        a, b = [(p.read*.001, p.stamp*.001, p.gap) for p in src[-2:]]
        old = setup_lesson.Arc.issue(a, b, setup_lesson.Model())
        assert pred["estimate"]["secant"]["low"]["host"] == pytest.approx(1000*old.when(src[-3].gap))


def test_no_future_or_rejected_positions_are_needed():
    for points in study.load()[0].values():
        prefix = study.prefix(points)
        assert len(prefix) >= 4
        assert study.prefix(prefix[:-1]) == []
        assert study.clock.labels(points)[0] == prefix[-3].stamp
        attacked = [replace(p, gap=1e4) if not p.kept or i >= len(prefix) else p
                    for i, p in enumerate(points)]
        assert study.issue(study.prefix(attacked)) == study.issue(prefix)
        assert study.issue(study.prefix(prefix)) == study.evaluate(points)["pred"]


@pytest.mark.parametrize("a,b", [(5, 12), (1, -7), (23, 22), (3, 3)])
def test_endpoint_bounds_cover_events_in_the_entire_bracket(a, b):
    lo, hi = study.advantage(a, b, [-10., 10.])
    gains = [abs(a-t)-abs(b-t) for t in np.linspace(-10, 10, 401)]
    assert lo == pytest.approx(min(gains))
    assert hi == pytest.approx(max(gains))


def test_primary_and_missing_targets():
    out = saved("results.json.gz")
    rows = [dict(attempt=n, **study.evaluate(pts)) for n, pts in study.load()[0].items()]
    assert rows == out["rows"]
    assert study.summarize(rows) == out["stats"]
    assert [r["attempt"] for r in rows if r["pred"]["long"]] == [52, 58]
    assert [r["attempt"] for r in rows if r["target"]["low"] is None] == [52]
    assert [r["attempt"] for r in rows if r["target"]["cross"] is None] == [52, 57]
    for event in ("low", "cross"):
        m = out["stats"]["later"]["nominal"][event]["modes"]["learn"]
        assert m["controls"]["host"]["gain"] > 0 > m["controls"]["host"]["omission"]


def test_phase_rotation_and_delivery():
    rotations = saved("phase.json.gz")
    assert phase.summary(rotations["rows"]) == rotations["stats"]
    for i in range(25):
        sequence = phase.sequence(26, i)
        assert sorted(map(round, phase.diff(sequence))) == [32]*23+[48]*2
    observed = saved("delivery.json")
    assert observed["stats"]["slots"]["n"] == 80
    for i, (n, points) in enumerate(study.load()[0].items()):
        assert rotations["rows"][i] == dict(attempt=n, **phase.replay(points))
        r = observed["rows"][i]
        assert r == dict(attempt=n, **delivery.evaluate(points))
        assert r["survive"] >= 1
        prefix = [p.stamp for p in points if p.read <= study.prefix(points)[-1].read]
        assert r["anchor"] == prefix[-1]
        # Extending the requested forecast horizon does not refine the prefix.
        a, _ = delivery.issue(prefix, 1)
        b, _ = delivery.issue(prefix, 10)
        assert all(a[k] == b[k][:1] for k in a)


def test_stamp_prediction_respects_receipts_and_reproduces_fresh_subset():
    data = saved("delivery.json")
    fresh = {mode: [] for mode in data["stats"]}
    count = 0
    for row, pts in zip(data["rows"], study.load()[0].values(), strict=True):
        at = study.prefix(pts)[-1].read
        unread = [p for p in pts if p.read > at][:10]
        assert len(unread) == row["n"] == 10
        for i, p in enumerate(unread):
            count += abs(row["err"]["slots"][i]) < 1.
            if p.stamp > at:
                for mode in fresh:
                    fresh[mode].append(abs(row["err"][mode][i]))
    assert count == 73
    assert len(fresh["slots"]) == 78
    assert np.mean(fresh["slots"]) == pytest.approx(.988974359)
    assert np.mean(fresh["period"]) == pytest.approx(6.913336006)
