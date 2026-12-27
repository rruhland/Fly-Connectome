"""CL1838. Verify causal prediction, masked updates and matched action contrasts."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import impact_chords as opt
from scripts.continual import impact_chords_diagnostic as check


@pytest.fixture(scope="module")
def data():
    return opt.read(opt.ROOT/"results.json.gz")


@pytest.fixture(scope="module")
def film():
    return opt.read(opt.ROOT/"diagnostic.json.gz")


def parabola():
    def height(t):
        return 1.7 + (-95. if t < 0. else 57.)*t - opt.G*t*t/2
    return [(1000*t+17, t, height(t)) for t in (-.074, -.033, 0., .031, .072, .099)]


def test_irregular_times_and_public_read_units():
    _, p, z = opt.drop(0, parabola())
    assert p.read == pytest.approx(.048)
    assert p.descent == pytest.approx(1.)
    assert p.observed(z) == pytest.approx(.60)
    assert p.height_at(p.rise, z[1]) == pytest.approx(z[2])
    assert z[1] > p.read


def test_missing_label_and_missing_prefix_do_not_teach():
    marks = parabola()
    missing = [*marks[:-1], (*marks[-1][:2], None)]
    agent = opt.Learner(dict(carry=opt.SIMPLE))
    rows = agent.sequence([opt.drop(0, []), opt.drop(1, missing), opt.drop(2, marks)], 0)
    assert "prediction" not in rows[0] and "errors" not in rows[1]
    assert rows[1]["prediction"] == rows[2]["prediction"]
    assert agent.count["carry"] == 1


def test_feedback_affects_only_subsequent_decisions():
    event = opt.drop(0, parabola())
    altered = (*event[:2], (*event[2][:2], event[2][2]+2.))
    def play(first):
        return opt.Learner(dict.fromkeys(("carry", "frozen"), opt.SIMPLE)).sequence([first, event], 0)
    a, b = play(event), play(altered)
    assert a[0]["prediction"] == b[0]["prediction"]
    assert a[1]["prediction"]["carry"] != b[1]["prediction"]["carry"]
    assert a[1]["prediction"]["frozen"] == b[1]["prediction"]["frozen"]


def test_repeated_frames_and_weak_descent_are_unsupported():
    points = [(0., t, y) for _, t, y in parabola()]
    with pytest.raises(ValueError):
        opt.secant(points[1], points[1], 0.)
    points[0] = (0., -.074, -1.)
    assert opt.evidence(points[:4]) is None


def test_feedback_clips_without_hiding_large_misses():
    key, p, z = opt.drop(0, parabola())
    agent = opt.Learner(dict(carry=opt.SIMPLE))
    row, = agent.sequence([(key, p, (*z[:2], 100.))], 0)
    assert row["ratio"] > 1.5 and abs(row["errors"]["carry"]) > 90.
    assert agent.rhs["carry"][0] == pytest.approx(.7)


def test_pins_and_coverage(data, film):
    for d in (data, film):
        assert all(sha256(Path(f).read_bytes()).hexdigest() == val for f, val in d["pins"].items())
    assert data["acquisition"] == dict(total=137, issued=137, n=128)
    assert [r["key"] for r in data["rows"]["real"] if "errors" not in r] == [53]
    assert [r["key"] for r in data["rows"]["sim"] if "prefix" not in r] == [181311, 181336]
    for k in ("real", "sim", "table"):
        assert data["stats"][k]["late"] == 0
    assert not any(data["gate"].values())


def test_restarts_and_sign_controls(data):
    assert data["counts"][0]["positive"] == 0
    assert data["counts"][0]["negative"] == 4
    assert data["counts"][0]["carry"] == 7
    for rows in (data["rows"]["sim"], data["rows"]["real"]):
        for r in rows:
            if "prediction" in r and not r["prior_n"]:
                assert r["prediction"]["carry"] == r["prediction"]["frozen"]
                assert r["prediction"]["cold"] == r["prediction"]["fixed"]


def test_table_return_restarts_and_distinct_continuous_history(data, film):
    probes = data["rows"]["probe"]
    assert [r["prior_n"] for r in probes if r["order"] == 0] == [7]*8
    assert data["rows"]["table"][-1]["prior_n"] == 50
    out = check.probe(data)
    np.testing.assert_allclose(out["delta"], film["deletion"]["delta"])
    assert out["held"]["mae"]["none"] == out["held"]["mae"]["skip"]
    assert out["refit"]["mae"]["none"] < out["refit"]["mae"]["slopes"]
    assert out["refit"]["mae"]["slopes"] < out["refit"]["mae"]["intercept"]
    assert out["refit"]["mae"]["full"] > out["refit"]["mae"]["intercept"]


def test_early_shift_is_bounded_and_no_change_before_the_read(data, film):
    extra = check.donor(data)
    for r, add in zip(film["rows"], extra, strict=True):
        np.testing.assert_allclose(r["shift"], add["shift"])
        assert np.max(np.abs(add["shift"])) <= 1.
        if not r["eligible"]:
            assert max(r["first_change"]) == -1
        p = np.asarray(r["pitch"])
        changed = np.any(p != p[:1], axis=2)
        at = np.where(changed.any(1), changed.argmax(1), -1)
        np.testing.assert_array_equal(at, r["first_change"])
        assert np.all(at[at >= 0] >= r["cut"]-r["eligible"])
        assert np.all(at < r["cut"])


def test_grades_controls_and_retained_wins(film):
    assert list(check.ROLES) == film["roles"]
    summary = check.aggregate(film["rows"])
    for key in ("powers", "high", "floor", "strong", "turns", "issued", "shifted", "gain", "loss"):
        np.testing.assert_array_equal(summary[key], film["stats"]["all"][key])
    assert summary["eligible"] == 46 and summary["periods"] == 94
    assert summary["gain"].sum() == 0
    assert summary["shifted"][1] == summary["before"][1] == 18
    assert summary["powers"][1] == summary["powers"][0] == 77
    assert summary["strong"][1] == 65 < summary["strong"][0]
    assert summary["shape_vs_blank"] == 9


def test_reproducible_support_chart(data, film):
    from scripts.continual import impact_chords_plot as plot
    from xml.etree.ElementTree import fromstring
    svg = plot.chart(data, film)
    assert svg == (opt.ROOT/"transfer.svg").read_text()
    root = fromstring(svg)
    assert len(root.findall(".//{*}circle")) == 128+7+46+44


def test_ridge_update_matches_stacked_solution(data):
    w = np.array(data["priors"]["carry"])
    x, y = [], []
    for row in data["rows"]["real"]:
        p = opt.Prefix(**row["prefix"])
        design = np.array(x).reshape(-1, 4)
        b = np.linalg.solve(design.T@design+np.eye(4), w+design.T@np.array(y))
        assert p.features() @ b == pytest.approx(row["prediction"]["carry"])
        if "ratio" in row:
            x.append(p.features())
            y.append(row["ratio"])
