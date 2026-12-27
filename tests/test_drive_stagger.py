"""CL1900. Common prefixes, teacher isolation, perturbations and retained awards."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import drive_stagger as policy, drive_stagger_teacher as teacher
from scripts.continual import drive_stagger_memory as memory, drive_stagger_score as score
from scripts.continual import drive_stagger_transfer as trial, drive_stagger_review as review


def demo():
    return trial.read(teacher.OUT)


def test_preserve_ten_even_under_advance():
    tape = np.arange(230).reshape(46, 5)/300.
    for d in policy.GRID:
        t = policy.shift(tape, *d)
        np.testing.assert_array_equal(t[:10], tape[:10])
        assert np.max(abs(t)) <= .8
    np.testing.assert_array_equal(policy.shift(tape, 0, 0), tape)


def test_delay_groups_and_end():
    x = np.arange(230).reshape(46, 5)/300.
    y = policy.shift(x, 3, -2)
    np.testing.assert_array_equal(y[10:, 1:4], x[7:-3, 1:4])
    np.testing.assert_array_equal(y[10:-2, ::4], x[12:, ::4])
    assert not y[-2:, ::4].any()


def test_teacher_baseline_and_clipping():
    base = np.full((46, 5), .7)
    codes = np.stack((np.zeros(10), np.full(10, 2.5)))
    out = teacher.apply(base, [0, 0, .42], np.full((3, 5), .08), codes)
    np.testing.assert_array_equal(out[0], base)
    np.testing.assert_array_equal(out[1, :10], base[:10])
    assert abs(out[1]).max() == .8


def test_one_key_only_and_ablations():
    key, adjustment = trial.sample(demo())
    limits = np.full((3, 5), .086)
    tape = np.zeros((46, 5))
    d, x = memory.retrieve(key, adjustment, key, tape, limits)
    assert d == 0 and not x[0].any()
    np.testing.assert_array_equal(x[3], -x[1])
    assert np.any(x[2] != x[1]) and not x[:, :10].any()
    assert memory.retrieve(key, adjustment, key+memory.SCALE, tape, limits)[1] is None


def test_teacher_grade_rejection():
    row = deepcopy(trial.read(policy.OUT)['rows'][0])
    row['robust'][5] = True
    with pytest.raises(AssertionError):
        score.verify_grid(row)


def test_all_runs_and_digests():
    for report in (review.RESULT, score.RESULT):
        pins = json.loads(report.read_text())['pins']
        assert all(trial.digest(p) == h for p, h in pins.items())
    data = demo()
    assert score.summarize(trial.read(policy.OUT), data) == json.loads(score.RESULT.read_text())['rows']
    report = review.summarize(trial.read(trial.OUT), trial.read(trial.lab.native.OUT), data)
    archived = json.loads(review.RESULT.read_text())
    assert {k: archived[k] for k in report} == report


def test_robust_distinct_from_nominal():
    rows = json.loads(review.RESULT.read_text())['rows']
    source, = [r for r in rows if r['i'] == 20]
    assert source['nominal'][0][1] and not source['strict']
    assert source['counts'] == [[0, 1], [0, 0]]
    assert sum(r['nominal'][0][0] and not r['nominal'][0][1] for r in rows) == 2
