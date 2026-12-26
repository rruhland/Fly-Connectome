"""CL1643. Temporal and data separation checks on passive predictions."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import wrist_bridge as bridge, wrist_bridge_score as study


def example():
    pause = [(i / 32, i / 32 + .01, [0., 100., 10.],
              dict(stamp=i / 32, ball=[0., 80., 20.]), [0., 0., 0.]) for i in range(12)]
    later = [(.40, .42, 110., .40, 100.), (.43, .46, 120., .43, 120.),
             (.45, .46, None, .45, 140.), (.47, .48, 135., .45, 140.),
             (.50, .51, 150., .50, 180.)]
    return pause + [(s, t, None if y is None else [0., y, 10.],
                     dict(stamp=u, ball=[0., v, 20.]), [0., 0., 0.]) for s, t, y, u, v in later]


def predict(data):
    return bridge.issue(bridge.examples(data), {'carry': bridge.Memory()})


def test_same_read_labels_never_change_current_forecasts():
    data = example()
    original = predict(data)
    data[13][2][1] = 200.
    changed = predict(data)
    assert original[:2] == changed[:2]
    assert original[2]['base'] != changed[2]['base']
    assert original[1]['anchor'] == .40
    assert original[1]['predictions']['unit'] == 130.
    assert original[1]['counts']['carry'] == 0
    assert original[2]['counts']['carry'] == 1


def test_duplicate_hand_cannot_teach_and_anchor():
    rows = predict(example())
    assert rows[2]['reused'] and not rows[2]['learn']
    assert rows[3]['anchor'] == .43
    assert rows[3]['counts']['carry'] == 1
    bad = example()
    bad[-2][3]['ball'][1] += 1
    with pytest.raises(AssertionError):
        bridge.examples(bad)


def test_unchanged_prefix_and_pause_size():
    data = example()
    assert predict(data)[:2] == predict(data[:-2])
    bad = deepcopy(data)
    for row in bad[:12]:
        row[2][2] = 0.
    with pytest.raises(ValueError):
        bridge.examples(bad)


def test_public_replay_is_identical_without_grading_files():
    saved = json.loads(gzip.decompress((study.ROOT / 'results.json.gz').read_bytes()))
    files = []
    blind = study.replay(files)
    assert len(files) == 8 and all('cost' not in str(p) for p in files)
    assert json.loads(json.dumps(blind, default=lambda a: a.tolist())) == saved['histories']
    for group in blind:
        for item in group['offers']:
            assert all(r['read'] >= r['hand'] and r['anchor_read'] < r['read'] for r in item['rows'])
            assert all(not r['learn'] for r in item['rows'] if r['absent'] or r['reused'])
            assert all(r['counts']['frozen'] == 0 for r in item['rows'])
        first = group['offers'][0]['rows']
        assert all(r['predictions']['carry'] == r['predictions']['reset'] for r in first)


def test_rows_and_pinned_score():
    saved = json.loads(gzip.decompress((study.ROOT / 'results.json.gz').read_bytes()))
    for p, h in saved['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h
    rows = saved['rows']
    assert len(rows) == 22 and len(saved['missing']) == 2
    assert all(r['receipt']['absent'] for r in rows)
    assert len({(r['seed'], r['stamp']) for r in rows}) == 22
    assert sum(r['receipt']['reused'] for r in rows) == 1
    for mode, stats in saved['stats']['all'].items():
        error = [abs(r['receipt']['predictions'][mode] - r['target']) for r in rows]
        assert np.isclose(sum(error) / len(rows), stats['pixels'])
        assert sum(v <= r['receipt']['radius'] for r, v in zip(rows, error)) == stats['within']
