from pathlib import Path

import numpy as np

from scripts.experimental import tt243_full_table as benchmark
from scripts.experimental import tt246_receiver_audit as optical
from scripts.experimental import tt246_receiver_pilot as fallback
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_stock_gate_boundaries_are_open_and_global_width_is_not_a_gate():
    x = np.array([0.76, -0.9, 0.90, 3., -0.91, 0.])
    assert optical.stock_gate(x) == 'eligible'
    x[1] = -.49
    assert optical.stock_gate(x) == 'too_short'
    x[1] = -1.62
    assert optical.stock_gate(x) == 'too_deep'
    x[1], x[2] = -.8, .77
    assert optical.stock_gate(x) == 'too_low'
    assert optical.stock_gate(None) == 'optics_unavailable'


def test_reach_windows_use_the_body_predicate_not_the_receiver_line():
    class Containment:
        def generous_gap(self, xyz):
            return xyz[:, 0] - .25

        swept_gap = generous_gap

    path = np.asarray([[t, x, y, .9, 0., -2., 0., 0., 0., 0.] for t, x, y in
                       ((.02, 0., -.70), (.06, .1, -.75), (.22, .3, -1.25), (.32, .12, -1.84))])
    np.testing.assert_array_equal(fallback.windows(path, Containment()), path[[1, 3]])


def test_receipt_preserves_exact_baseline_actions_and_real_score():
    plan = _read(fallback.PLAN)
    assert plan['policy_sha256'] == _hash(Path(fallback.__file__))
    a = _read(benchmark.ROOT / 'full.json.gz')
    b = _read(fallback.ROOT / 'body.json.gz')
    assert a['cards'] == b['cards'] == plan['assessment']
    assert len(a['rows']) == len(b['rows']) == 12
    for previous, current in zip(a['rows'], b['rows'], strict=True):
        for key in ('actions', 'events', 'placements', 'score', 'memory'):
            assert previous[key] == current[key]
        assert not current['planner'].get('body_issued')
    assert sum(row['score']['learner'] for row in b['rows']) == 1


def test_exact_camera_replay_distinguishes_exclusion_and_nominal_failures():
    d = _read(optical.ROOT / 'full.json.gz')
    assert d['source_sha256'] == _hash(benchmark.ROOT / 'full.json.gz')
    assert d['summary'] == optical.summarize(d['games'])
    assert d['summary']['outside'] == 4
    assert d['summary']['missed_not_excluded'] == 8
    assert d['summary']['missed_not_excluded_without_search'] == 0
