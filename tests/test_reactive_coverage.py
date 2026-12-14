import json

import numpy as np

from scripts.continual import reactive_coverage as study


def test_split_uses_ordered_heights_and_needs_two_consistent_finishes():
    h = np.array([1., 1.013, .99])
    y = np.eye(3, dtype=bool)
    assert study.split(y, h) is None
    y[0, 2] = True
    r = study.split(y, h)
    assert r['actions'] == [0, 1]
    np.testing.assert_allclose(r['gap_mm'], 13.)
    y[0, 1] = True
    assert study.split(y, h)['gap_mm'] is None


def test_coincident_heights_cannot_trigger_distinct_finishes():
    y = np.array([[1, 0, 1], [0, 1, 0]], bool)
    assert study.split(y, np.array([1., 1., .99])) is None


def test_each_certificate_wins_all_three_and_respects_gap():
    data = study.report()
    assert data == json.loads((study.ROOT/'results.json').read_text())
    old, _, parts, _, _ = study.load()
    for row in data['details']:
        j = study.NAMES.index(row['phase'])
        y, heights = parts[row['i'], j]
        rule = row['rule']
        assert y[:, 0].any()
        if rule is not None:
            if rule['threshold'] is None:
                assert y[rule['actions'][0]].all()
            else:
                higher = heights > rule['threshold']
                np.testing.assert_allclose(1000*(heights[higher].min()-heights[~higher].max()),
                                           rule['gap_mm'])
                actions = np.take(rule['actions'], higher.astype(int))
                assert y[actions, np.arange(3)].all()
    for j, stage in enumerate(study.NAMES):
        ids = data['by_time'][stage]['ids']
        assert ids['same'] == np.flatnonzero(old[:, 1+j].all(2).any(1)).tolist()
        assert set(ids['same']) <= set(ids['gap10']) <= set(ids['gap5']) <= set(ids['gap2'])
        assert set(ids['gap2']) <= set(ids['any']) <= set(ids['nominal'])
