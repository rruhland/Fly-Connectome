from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import contact_budget as study
from scripts.continual import contact_budget_score as score


def test_coefficient_switches_do_not_overlap():
    @contextmanager
    def runtime():
        yield model.source()
    model = SimpleNamespace(source=lambda: 's.elastic + s.elastic', runtime=runtime)
    with study.changed(model, 2) as second, study.changed(model, 3) as third:
        assert 'count>=1' in second and 'count>=1' not in third
        assert 'count>=2' in third and 'count>=2' not in second
        assert model.source() == 's.elastic + s.elastic'


def test_approach_match_rejects_timing_and_previous_rise_changes():
    h = np.ones((6, 5, 5))
    alt = h.copy()
    alt[:, 2:, 1] += .1
    study.matching(h, alt, 3)
    for i, j in [(2, 3), (1, 1)]:
        bad = alt.copy()
        bad[0, i, j] += 1e-6
        with pytest.raises(AssertionError):
            study.matching(h, bad, 3)


def test_first_free_hit_and_expiry_are_not_scored():
    h = np.zeros((1, 3, 5, 5))
    h[:, :, 1:4] = [.051, .045, .07, .6, 0.]
    h[0, 0, 1, 0] = .05
    h[0, 1, 2, 3] = .9
    assert study.counts(h, .9).tolist() == [[0, 1, 3]]


def test_projection_bounds_and_locked_opening():
    row = json.loads(study.PREFIX.read_bytes())['panels']['CL1508']['rows'][0]
    base = np.array(row['commands'][0])
    demands = np.random.default_rng(14).normal(0, 30, (32, len(base), 3))
    for mode in study.SEARCH:
        candidates = study.project(row, demands, mode)
        if mode in ('fixed', 'later'):
            assert np.all(candidates[:, :study.lock(row)] == base[:study.lock(row)])
        if mode == 'up':
            assert np.all(candidates[:, row['start'], 1:4] == base[row['start']-1, 1:4]-7)
        for tape in candidates:
            study.check(row, tape, mode)


def test_all_reports_match_their_inputs():
    src = json.loads((study.ROOT/'results.json').read_bytes())
    report = json.loads((study.ROOT/'summary.json').read_bytes())
    for d in (src, report):
        assert study.pins([Path(p) for p in d['pins']]) == d['pins']
    for i, name in enumerate(score.NAMES):
        for law, stats in report['stats'].items():
            assert score.statistics(src['rows'], law, i) == stats[name]
        assert score.thresholds(np.array(report['worst'])[:, :, i]) == report['threshold'][name]
        assert score.motion(src['rows'], i) == report['motion'][name]
