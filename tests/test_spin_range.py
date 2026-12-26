"""Checks for CL1499 fixed witnesses and spin routing."""
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import spin_range as s


def test_conditions_preserve_non_x_and_route_by_original_sign():
    for x in (-23., 23.):
        values = list(s.conditions(np.array([x, -2., 4.])))
        assert len(values) == 28
        assert sum('pilot' in groups for _, _, groups in values) == 6
        for vector, ids, subsets in values:
            assert 'broad' in subsets
            if vector[0] != 0:
                assert ids == [int(x * vector[0] < 0)]
            else:
                assert ids == [0, 1]
            if 'zero' not in subsets:
                assert vector[1:] == [-2., 4.]
        assert values[-1][0] == [0., 0., 0.]


def test_added_delay_shifts_pitch_and_respects_stop():
    original = np.arange(40).reshape(8, 5)
    delayed = s.delay(original, 3, 6)
    np.testing.assert_array_equal(delayed[:, ::4], original[:, ::4])
    np.testing.assert_array_equal(delayed[:3], original[:3])
    np.testing.assert_array_equal(delayed[3:6, 1:4], original[2:5, 1:4])
    assert (delayed[6:, 1:4] == original[4, 1:4]).all()
    np.testing.assert_array_equal(s.delay(original, None, 6), original)


def test_zero_requires_both_routes():
    trial = dict(sets=['zero'], routes=[0, 1], runs=[2, 0], clearance=[5., -2.])
    record = dict(assignments={'recorded': {'active': [0, 1]}}, trials=[trial])
    assert s.assess(record, 'recorded', 'active', 'zero') == {'runs': 0, 'clearance': -2.}


def test_pins_and_replay():
    for path in (s.MENU, s.ROOT / 'results.json', s.ROOT / 'grid.json'):
        pins = json.loads(path.read_text())['pins']
        assert pins == s.cue.pins(map(Path, pins))
    history = json.loads(gzip.decompress(s.HISTORY.read_bytes()))
    assert json.loads(s.report(history)) == json.loads((s.ROOT / 'results.json').read_text())
    for panel, rows in history.items():
        assert len(rows) == (8 if panel == 'table' else 32)
        for record in rows:
            assert len(record['trials']) == 28
            for mode in s.MODES:
                choices = record['assignments'][mode]
                assert len(set(choices['common'])) == 1
                for role in set(s.ROLES) - set(record['roles']):
                    assert choices[role] == choices['original']


def test_grid_cannot_beat_any_included_failure():
    history = json.loads(gzip.decompress(s.HISTORY.read_bytes()))
    grid = json.loads((s.ROOT / 'grid.json').read_text())['rows']
    for panel, records in history.items():
        for record, result in zip(records, grid[panel], strict=True):
            assert record['seed'] == result['seed']
            for role in ('original', 'common'):
                for mode in s.MODES:
                    bounds = result[mode + '_' + role]
                    assert -1 <= bounds['limit5'] <= bounds['limit'] <= 40
                    if bounds['limit5'] >= 5:
                        for subset in ('gentle', 'zero_x'):
                            outcome = s.assess(record, mode, role, subset)
                            assert outcome['runs'] >= 1 and outcome['clearance'] >= 5.
