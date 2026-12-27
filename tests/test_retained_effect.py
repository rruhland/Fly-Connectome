"""Checks for CL1686 memory, branch indexing, causal feedback and evidence."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import retained_effect as memory

ROOT = Path('artifacts/cl1686_retained_effect')


def read(stem):
    return json.loads(gzip.decompress((ROOT/(stem+'.json.gz')).read_bytes()))


def prior():
    return np.r_[np.zeros(24), np.eye(24).ravel()][None]


def test_response_variance_includes_covariance():
    m = prior()
    p = m[0, 24:].reshape(24, 24)
    p[0, 2] = p[2, 0] = .25
    p[1, 3] = p[3, 1] = .3
    assert memory.uncertainty(m)[0] == 9.5
    for k in memory.RULES:
        assert not memory.replace(k, 4, None)
        assert memory.replace(k, None, 4)
    assert not memory.replace('information', 4, 4)
    assert memory.replace('information', 4, 3)
    assert memory.replace('least', 4, 5)


def test_response_uses_only_paired_readings_and_preserves_prior():
    x = np.array([[[1., 0, 0], [0, 0, 0]]])
    y = np.array([[[0., 0, 0], [4., 0, 0], [6., 0, 0]]])
    m = prior()
    post = memory.update(m, x, y)
    np.testing.assert_array_equal(m, prior())
    np.testing.assert_array_equal(post[0, :24], np.r_[2., 1., np.zeros(22)])
    assert memory.uncertainty(post)[0] == 8
    with pytest.raises(ValueError):
        memory.update(m, x, y[:, :-1])


def test_phase_receipt_keeps_command_before_revision():
    from scripts.continual.retained_effect_phase import segments
    x = np.array([[[1., 0, 0], [0, 0, 0], [0, 0, 0]]])
    y = np.array([[[0., 0, 0], [4., 0, 0], [6., 0, 0], [12., 0, 0]]])
    states, lengths = segments(prior(), x, y, 2, 3)
    np.testing.assert_array_equal(lengths, [1, 1, 1])
    np.testing.assert_array_equal(states[0], memory.update(prior(), x, y))
    np.testing.assert_array_equal(states[1:, 0, :3], np.diag([2., 1., 3.]))


def test_consistent_paths_can_disagree_with_offer_maxima():
    scores = [[1], [0, 2], [3, 1, 1, 0]]
    np.testing.assert_array_equal(memory.sequence(scores),
        [[1, 0, 3], [1, 2, 1], [1, 0, 1], [1, 2, 0]])
    d = memory.limits(scores, [1, 2, 1])
    assert d['per_offer'] == [1, 2, 3] and d['max_hits'] == 4
    assert d['protected_paths'] == 1 and d['protected_repeat'] == 1


def test_dual_read_respects_public_arrival():
    from scripts.continual.retained_effect_gate import masks, MODES
    def select(value):
        return dict(zip(MODES, masks(6, (2, value), (4, value)), strict=True))
    for key in ('energy', 'reverse', 'cold', 'revision'):
        np.testing.assert_array_equal(select(True)[key][:2], select(False)[key][:2])
    assert select(True)['energy'].tolist() == [False]*2+[True]*4
    assert select(False)['cold'].tolist() == [True]*2+[False]*4
    assert select(True)['revision'].tolist() == [False]*4+[True]*2


def test_whole_bounds_and_slot_scores():
    data = read('results')
    assert len({r['seed'] for r in data['rows']}) == 48
    for r in data['rows']:
        t = r['table']
        assert t['information']['hits'] == t['carry']['hits']
        assert r['trees']['cumulative']['hits'][-1] == t['carry']['hits']
        assert r['trees']['cumulative']['hits'][0] == t['reset']['hits']
        for k in ('first', 'last', 'information', 'least'):
            assert r['trees']['slot']['hits'][t[k]['path']] == t[k]['hits']
            assert t[k]['source'] is None or t[k]['source'] < r['offer']
    for tree in ('slot', 'cumulative'):
        limits = [g[tree]['hits'] for groups in data['ceilings'].values() for g in groups]
        assert sum(v['max_repeat'] for v in limits) == 16
        assert sum(v['max_hits'] for v in limits) == 61


def test_phase_paths_and_read_intervention():
    phase = {r['seed']: r for r in read('phase')['rows']}
    early = phase[168421]['scores']['hits']
    late = phase[168424]['scores']['floor']
    assert len(early) == 25 and len(late) == 3125
    assert sum(x >= 2 for x in late) == 18
    assert not any(x >= 2 and early[i % 25] for i, x in enumerate(late))
    for row in phase.values():
        for k, index in row['paths'].items():
            assert row['table'][k]['hits'] == row['scores']['hits'][index]
    readout = {r['seed']: r['table'] for r in read('read')['rows']}
    for row in readout.values():
        assert row['energy']['hits'] == row['carry']['hits']
        assert row['cold']['hits'] == row['reset']['hits']
    assert readout[168421]['future']['hits'] == 1
    assert readout[168424]['future']['floor'] == 2
