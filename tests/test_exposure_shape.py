"""CL1713. Held-template measurement, causal features and independent graded outcomes."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual import exposure_shape as shape
from scripts.continual import exposure_shape_score as s
from scripts.continual import exposure_shape_pairs as pairs


def test_symmetric_background_subtraction_and_degenerate_case():
    background = np.full((100, 100, 3), 110, np.uint8)
    foreground = background.copy()
    color = np.array([30., 126., 229.])
    foreground[47:54, :, :] = color
    observed = shape.profile(foreground, background, (50, 50), 10., color)
    assert observed.max() == pytest.approx(.96)
    assert np.allclose(observed, observed[::-1])
    assert not shape.profile(background, background, (50, 50), 10., color).any()
    assert shape.profile(foreground, background, (50, 8), 10., color) is None
    assert shape.occupancy(shape.basis(observed), np.zeros_like(observed)) is None


def test_asymmetry_and_mirror_without_simulator_labels():
    ref = np.maximum(0., 1 - shape.GRID**2)
    dictionary = shape.basis(ref)
    mix = .8 * dictionary[:, 10] + .2 * dictionary[:, 28]
    w = shape.occupancy(dictionary, 20 * mix)
    mirrored = shape.occupancy(dictionary, 20 * mix[::-1])
    assert np.all(w >= 0) and w.sum() == pytest.approx(1.)
    assert np.allclose(w[::-1], mirrored)
    assert shape.moments(w)[2] > .5
    assert np.allclose(np.array(shape.moments(w)) * [-1, 1, -1, -1, 1], shape.moments(mirrored))


def test_missing_next_mark_cannot_skip_to_better_one():
    marks = [dict(mark=None if d is None else dict(gap=d)) for d in (6., 3., None, 1.7, 3.)]
    assert list(s.cues(marks)) == [(0, 1)]
    with pytest.raises(ValueError):
        s.validate([dict(read=.10, stamp=.11)])


@pytest.fixture(scope="module")
def films():
    return json.loads(gzip.decompress(s.VIEWS.read_bytes()))["views"]


def test_available_prefix_gets_same_readout(films):
    assert len(films) == 108
    for f in films[60:]:
        data = s.extract(f["side"], f["wrist"])
        for i, cue in enumerate(data):
            a, b = ([m for m in f[k] if m["read"] <= cue["read"]] for k in ("side", "wrist"))
            partial = s.extract(a, b)[i]
            for method in s.METHODS:
                assert np.array_equal(cue["vectors"][method], partial["vectors"][method])


def test_identical_inputs_until_first_changed_exposure(films):
    for i in range(0, len(films), 3):
        a, b, c = films[i:i+3]
        for k in ("side", "wrist"):
            n = a[k + "_shared"]
            assert n >= 5 and a[k][:n] == b[k][:n] == c[k][:n]


def test_deadlines_do_not_enter_held_out_forecasts(films):
    modified = [dict(f, deadline=f["deadline"] + .08)
                if f["room"] >= 10 and f["deadline"] else f for f in films]
    first = s.score(films)
    other = s.score(modified)
    for stage in ("near", "next"):
        for a, b in zip(first[stage]["trials"], other[stage]["trials"], strict=True):
            for k in s.METHODS:
                assert a["modes"][k]["forecast_s"] == b["modes"][k]["forecast_s"]
                assert a["modes"][k]["call"] == b["modes"][k]["call"]


def test_all_timely_pair_calls_in_saved_summary():
    scores = json.loads(s.RESULTS.read_bytes())
    audit = json.loads(pairs.OUTPUT.read_bytes())
    for k in ("near", "next"):
        rows = scores[k]["trials"]
        assert len(rows) == 48 and sum(r["active"] for r in rows) == 32
        for name in s.METHODS:
            good, false = [], 0
            for r in rows:
                m = r["modes"][name]
                issued = m["presence"] >= .5 and m["forecast_s"] >= .1
                good.append(bool(issued and r["active"] and r["lead_ms"] >= 100
                                 and abs(m["error_ms"]) <= 1000 / 30))
                false += int(issued and not r["active"])
            assert sum(good) == scores[k]["summary"]["modes"][name]["correct"]
            assert false == scores[k]["summary"]["modes"][name]["false"]
            both = sum(good[i+1] and good[i+2] for i in range(0, 48, 3))
            assert both == audit[k]["summary"][name]["both"]
    assert not scores["next"]["passed"]
