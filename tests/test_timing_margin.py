import gzip
import json

import numpy as np
import pytest

from scripts.continual import timing_margin as study


@pytest.mark.parametrize('driver', [study.pilot, study.fresh])
def test_archive_matches_independent_grading(driver):
    key = '1736' if driver == study.pilot else '1737'
    d = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    rows = d['rows'][key]
    raw = json.loads((driver.ROOT/'results.json').read_bytes())
    for mode in driver.MODES:
        for a, b in [('hits', 'main'), ('high', 'high')]:
            n = np.array([r[mode][a] for r in rows])
            assert n.shape == (24, 13)
            assert np.min(n) >= 0
            np.testing.assert_array_equal(n[:, 6].reshape(4, 6).sum(1), raw['stats'][mode][b]['groups'])
        for row in rows:
            b = row[mode]
            if b['start'] is None:
                assert not b['verified'] and not any(b['hits'])
            assert b['failure'] == study.repeat_cause.first_failure(b['next'], b['limit'])
            assert b['error'] <= 1e-7


def test_command_diff_includes_changes_before_activation():
    def trial(v):
        return {'prefix': {'prep': [{'issued': x} for x in (0, v)]}, 'trace': [{'issued': v}]}
    assert study.onset(trial(1), trial(1)) == dict(preparation=None, play=None)
    assert study.onset(trial(1), trial(2)) == dict(preparation=1, play=0)
