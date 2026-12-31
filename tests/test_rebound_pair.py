"""CL2029 passive evidence and identifiability checks."""
import gzip
import json
import shutil
import subprocess
import sys

import pytest

from scripts.continual import rebound_pair as reader, rebound_pair_report as report

EXAMPLE = report.ROOT / "simulated-wait1.json"


@pytest.fixture
def copy():
    return json.loads(EXAMPLE.read_bytes())


def test_disconnected_review(tmp_path):
    source = shutil.copy(reader.__file__, tmp_path)
    fixture = shutil.copy(EXAMPLE, tmp_path)
    response = subprocess.run([sys.executable, "-I", "-S", source, fixture],
                              cwd=tmp_path, check=True, capture_output=True)
    value = json.loads(response.stdout)
    assert value["status"] == report.OK
    assert value["required_mm_s"] == pytest.approx(269., abs=.01)
    assert "notice" in value and str(tmp_path) not in response.stdout.decode()


def test_repeated_measurement_has_one_vote(copy):
    rows = copy["rows"]
    i = next(i for i in range(1, len(rows)) if rows[i-1]["wrist"] is not None
             and rows[i]["stamp"]-.065 < rows[i-1]["wrist"][0])
    rows[i]["wrist"] = list(rows[i-1]["wrist"])
    rows[i]["marks"][2] = list(rows[i-1]["marks"][2])
    assert reader.assess(copy)["distinct_wrist"] == len(
        {r["wrist"][0] for r in rows if r["wrist"] is not None})
    rows[i]["marks"][2][0] += 1
    with pytest.raises(ValueError):
        reader.assess(copy)


@pytest.mark.parametrize("bad", ["version3", "torn", "reversed", "future", "nan", "bad_radius"])
def test_no_active_or_unavailable_inputs(copy, bad):
    row = copy["rows"][0]
    if bad == "version3":
        copy.update(version=3, active=0.)
    elif bad == "torn":
        del row["wrist"]
    elif bad == "reversed":
        copy["rows"].reverse()
    elif bad == "future":
        row["wrist"][1] = row["sampled"]+.1
    elif bad == "nan":
        row["marks"][1][1] = float("nan")
    else:
        copy["blade"][2] = 0
    with pytest.raises(ValueError):
        reader.assess(copy)


def test_passive_assumptions_cannot_be_authenticated(copy):
    expected = reader.assess(copy)
    # A hand or fixture mimicking the same trajectory cannot be inferred from these values.
    copy.update(reason="externally supported", locks=[[0, True]], context=["synthetic"])
    assert reader.assess(copy) == expected
    copy.update(interval_fault={"reason": "timing"})
    assert reader.assess(copy)["status"] == "timing interruption"


def test_corroboration_requires_distinct_wrist_motion(copy):
    for row in copy["rows"]:
        row["wrist"] = None
    assert reader.assess(copy, require_wrist=False)["status"] == report.OK
    assert reader.assess(copy)["status"] == "wrist unconfirmed"


def test_measured_turns_and_blade_required(copy):
    held = json.loads(json.dumps(copy))
    for row in held["rows"]:
        row["marks"][1] = [300., 130., 12.]
    assert reader.assess(held)["status"] != report.OK
    for row in copy["rows"]:
        row["marks"][0] = None
    assert reader.assess(copy)["status"] == "blade unconfirmed"


def test_no_extrapolation():
    assert reader.infer(2., 1.6, 1.6, 1.28) is None
    assert reader.infer(1.4, .9, .9, .6) is None
    estimate = reader.infer(2., 1.24, 1.24, 1.24*.62)
    assert estimate["required_mm_s"] == pytest.approx(1000*reader.TARGET*.38/1.62)


def test_indistinguishable_contact_laws():
    curves = report.ambiguous()
    assert curves[240][:2] == curves[290][:2]
    assert curves[240][-1] == curves[290][-1]
    for speed, curve in curves.items():
        u, w = curve[2]
        assert (u+w)/2 == pytest.approx(reader.TARGET)
        assert (u-w)*500 == pytest.approx(speed)
        assert all(v < x and z < y and x*z >= y*v
                   for (x, y), (v, z) in zip(curve[1:], curve))


def test_results_lock_and_controls():
    data = report.report()
    assert data["nominal"]["observed"]["n"] == 129
    assert data["rendered"]["observed"]["n"] == 33
    assert data["stress"]["observed"]["n"] == 92
    assert data["nominal"]["observed"]["trimmed_gain"] > 0.
    assert data["nominal"]["active_radius"]["trimmed_gain"] < 0.
    assert all(report.OK not in result for result in data["controls"].values())
    assert 240. < max(data["ceilings_mm_s"].values()) < 290.


def test_hidden_grades_independent_of_reader():
    data = json.loads(gzip.decompress((report.ROOT / "results.json.gz").read_bytes()))
    for row in data["rows"]:
        if not row["damped"]:
            e = row["level"]
            d = reader.TARGET*(1-e)/(1+e)
            assert d == pytest.approx(row["target"])
            assert d/.85 == pytest.approx(row["coupling"])
            assert d == pytest.approx(row["radial"])
        else:
            assert row["target"] < row["radial"]
        assert not any(hit[0] for hit in row["hits"])


def test_denies_duplicate_keys(tmp_path):
    path = tmp_path / "bad.json"
    path.write_bytes(b'{"profile":"wait1",'+EXAMPLE.read_bytes()[1:])
    with pytest.raises(ValueError):
        reader.read(path)
