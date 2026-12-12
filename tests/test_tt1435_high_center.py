from pathlib import Path

import numpy as np

from scripts.experimental import tt1435_high_center as study


def test_cue():
    assert study.cue([0, -.9, 1.15, 0, -4., 1.])
    assert not study.cue(None)
    assert not study.cue([0, -.9, 1.15, 0, -3., 1.])
    assert not study.cue([0, -.9, 1.15, 0, -4., -1.])
    assert not study.cue([0, -.9, 1.15, 2, -4., 1.])


def test_miss_coverage_and_blocks():
    summary = study._read(study.ROOT/'summary.json')
    for f,h in summary['pins'].items():
        assert study._hash(Path(f)) == h
    rows = study.B.collapse(study._read(study.B.ROOT/'summary.json')['rows'])
    assert len(rows) == summary['n']
    assert {r['prefix'] for r in rows if not r['touched']} == {
        m['prefix'] for m in summary['misses']}
    assert len(summary['misses']) == 8
    assert len(summary['tests']) == 2
    for t in summary['tests']:
        assert study.cue(t['x'])
        results = t['results']
        assert results['prior']['hit'] is None
        for case in results.values():
            u = np.array(case['commands_issued'])
            assert np.max(np.abs(u)) <= .8000001 and not u[:,5].any()
        np.testing.assert_array_equal(results['raise']['commands_issued'][:16],
                                      -np.array(results['opposite']['commands_issued'][:16]))
        assert results['opposite']['hit'] is None
    assert sum(t['results']['raise']['legal'] for t in summary['tests']) == 1
