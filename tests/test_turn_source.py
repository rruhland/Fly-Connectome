import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.continual import turn_source as job


def test_every_observed_axis_matches_the_original_reversal_count():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k, v in r['pins'].items())
    for role, d in r['roles'].items():
        module = job.base if role == 'baseline' else job.limited
        saved = json.loads((module.ROOT/'results.json').read_bytes())
        for row, w in zip(d['rows'], saved['openings'][role], strict=True):
            assert row['observed'] == w['reference']['turns']
        for k, v in d['sums'].items():
            np.testing.assert_array_equal(np.sum([row[k] for row in d['rows']], axis=0), v)


def test_horizon_specific_replacement_obeys_limits():
    x = np.ones(5)
    records = [(4, x, x, -x), (1, x*.5, x, -x)]
    d = job.contrast(records, [x, -x, x], [0]*5)
    assert d['longer'] == [1]*5
    assert d['all'] == d['observed'] == [0]*5
