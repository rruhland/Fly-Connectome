"""Public-only shoulder simulation and event tests."""
import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.continual import capture_band as arm, capture_band_score as score
from scripts.continual.capture_band_phase import widths
from scripts.continual.capture_band_transfer import survivors


def parameters():
    return np.array([[0., .5, .5, 1., 1., 1., .0, .5, .5]])


@pytest.mark.parametrize("mode", arm.MODES)
def test_no_future_commands_or_trial_crosstalk(mode):
    p = parameters()
    p[0, 0] = 1.5
    u = np.zeros((9, 2))
    u[2:, 0] = -12
    sim = arm.simulate(u, p, mode)
    assert sim[4, 0, 0] == -3
    assert not sim[:4].any() and not sim[:, 0, 1].any()
    u[5:, :] = 50
    np.testing.assert_array_equal(arm.simulate(u, p, mode)[:6], sim[:6])


def test_capture_and_release_hysteresis():
    p = parameters()
    p[0, 5] = 5.
    u = np.full((6, 1), -8.)
    np.testing.assert_array_equal(arm.simulate(u, p)[:, 0, 0], [0, -4, -8, -6, -5, -4.5])
    np.testing.assert_array_equal(arm.simulate(u, p, "stop")[:, 0, 0], [0, -4, -8, -8, -8, -8])
    u[4, 0] = -13.
    assert arm.simulate(u, p)[5, 0, 0] == -8.5


def test_early_capture_depends_on_incoming_speed():
    p = parameters()
    p[:, 6] = 1.
    u = np.full((4, 1), -8.)
    assert arm.simulate(u, p)[2, 0, 0] == -2.
    assert arm.simulate(u, p, "fixed")[2, 0, 0] == -8.


def test_filter_sign_symmetry_and_invalid_input():
    p = parameters()
    x = np.tile(np.arange(5., 26., 5.), (90, 1))
    np.testing.assert_array_equal(arm.simulate(-x, p), -arm.simulate(x, p))
    assert arm.stable(p, "capture")[0]
    with pytest.raises(ValueError):
        arm.simulate(x, p+100)
    with pytest.raises(ValueError):
        arm.simulate(x*np.nan, p)


def test_threshold_direction_and_bias_width():
    q = np.column_stack([[0, -5, -10, -8, -7]]*2)
    np.testing.assert_array_equal(score.labels(q[:, 0]), [0, 1, 0])
    np.testing.assert_array_equal(score.labels(-q[:, 0]), [0, -1, 0])
    y = q.astype(float)
    y[3] = -8.75
    d = widths(y, q)
    assert d["first"] == d["second"] == d["same"] == .25
    assert d["independent"] == .0625
    assert widths(q, q)["same"] == 1.


def test_study_reissue_events_and_unchanged_pitch():
    primary = score.ROOT/"results.json.gz"
    saved = json.loads(gzip.decompress(primary.read_bytes()))
    rows = [{k:np.asarray(v) if isinstance(v, list) else v for k,v in record.items()}
            for record in saved["rows"]]
    u = score.pack(rows)[0]
    data = json.loads(gzip.decompress((score.ROOT/"transfer.json.gz").read_bytes()))
    assert data["pins"][str(primary)] == sha256(primary.read_bytes()).hexdigest()
    assert data["pins"][score.desk.SOURCE] == saved["pins"][score.desk.SOURCE]
    study = data["models"]["capture"]
    p = np.asarray([r["p"] for r in study["cohort"]])
    cost = np.asarray([r["cost"] for r in study["cohort"]])
    np.testing.assert_array_equal(survivors(p, cost, "capture", rows[0]), np.arange(len(p)))
    y = arm.simulate(u, p[:1])[:, 0]
    np.testing.assert_allclose(study["y"], y)
    r = score.assess(rows, y)
    assert r["strong"] == [[51, 8], [52, 8]] and not r["false"]
    held = [e for e in r["events"] if e["hold"]]
    assert [(e["id"], e["read"], bool(e["wrote"])) for e in held] == [
        (51, 8, True), (52, 8, False), (56, 23, False)]
    assert not score.assess(rows, y, .49)["strong"]


def test_bank_uses_same_strong_and_false_counts_as_per_record_grade():
    saved = json.loads(gzip.decompress((score.ROOT/"results.json.gz").read_bytes()))
    rows = [{k:np.asarray(v) if isinstance(v, list) else v for k,v in record.items()}
            for record in saved["rows"]]
    u = score.pack(rows)[0]
    cohort = json.loads(gzip.decompress((score.ROOT/"transfer.json.gz").read_bytes()))
    p = np.asarray([item["p"] for item in cohort["models"]["fixed"]["cohort"]])
    y = arm.simulate(u, p, "fixed")
    reports = [score.assess(rows, y[:, i]) for i in range(len(p))]
    subset = [r for r in reports if [51, 8] in r["strong"] and [52, 8] in r["strong"]]
    joint = score.envelope(rows, u, p, np.ones(len(p)), "fixed")["strong_both"]["all"]
    assert joint["n"] == len(subset) == 35
    assert joint["least_extra"] == min(len(r["false"]) for r in subset)
