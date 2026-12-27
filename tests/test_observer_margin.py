import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import observer_margin as study


def test_margin_pins_counts_and_contacts():
    d = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    assert study.replay.repeat_cause.pins(list(map(Path, d['pins']))) == d['pins']
    for key, modes, n in (('first', study.arrivals.MODES, 16), ('remount', study.grip.MODES, 24)):
        rows = [r for r in d['rows'] if r['panel'] == key]
        assert len(rows) == n
        for mode in modes:
            assert study.summary(rows, mode) == d['stats'][key][mode]
            for r in rows:
                y = r[mode]
                assert y['error'] < 1e-7 and y['measured'] < 1e-8
                assert len(y['hits']) == len(y['high']) == 13
                assert np.all(np.array(y['hits']) >= np.array(y['high']))
                assert y['failure'] == study.replay.repeat_cause.first_failure(y['next'], y['limit'])


def test_grade_independent_from_held_player():
    d = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    for r in d['rows']:
        if r['panel'] != 'first':
            continue
        checked = json.loads((study.arrivals.ROOT/f"check-{r['group']}.json").read_bytes())['row']
        for k in study.arrivals.MODES:
            assert r[k]['hits'][6] == checked[k]['hits']
            assert r[k]['high'][6] == checked[k]['high']
