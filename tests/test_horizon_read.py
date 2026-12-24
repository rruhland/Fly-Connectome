import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.continual import horizon_read as job, horizon_read_score as score


def test_select_preserves_both_original_arrays():
    start = np.zeros((45, 8))
    current = np.ones_like(start)
    short = job.readout('short', start, current)
    long = job.readout('long', start, current)
    np.testing.assert_array_equal(short[:2], 1)
    np.testing.assert_array_equal(short[2:], 0)
    np.testing.assert_array_equal(short+long, current)
    short[1] = 2
    long[0] = 3
    np.testing.assert_array_equal(current, 1)
    np.testing.assert_array_equal(start, 0)


def test_direction_needs_both_opening_and_whole_game():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    for path, digest in r['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    r['comparisons'] = {k: v['comparisons'] for k, v in r['tests'].items()}
    assert score.assess(r) == dict(tests=r['tests'], direction=r['direction'])
    for role in job.ROLES:
        assert r['counts'][role]['possible'] == r['counts'][role]['fitted']
        assert sum(r['counts'][role]['changed']) > 0
    r['position']['short']['reversals'] = 10
    r['position']['long']['reversals'] = 40
    r['movement']['short']['position']['reversals_per_s'] = 1
    assert score.assess(r)['direction']
    r['position']['long']['reversals'] = 39
    assert not score.assess(r)['direction']
    r['position']['long']['reversals'] = 40
    r['movement']['short']['position']['reversals_per_s'] = 100
    assert not score.assess(r)['direction']
