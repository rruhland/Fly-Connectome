"""CL1731. Unit and archive checks for paired launch-block teaching."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import paired_endings as policy

ROOT = Path('artifacts/cl1731_paired_endings')


def read(name):
    with gzip.open(ROOT/name) as stream:
        return json.load(stream)


def sample(uid, panel=914, pair=(False, True), gap=.07):
    return dict(id=uid, gap=gap, panel=panel, radius=.04, legal=pair)


def test_paired_contrast_and_ties():
    win = (.07, .04, False, True)
    loss = (.07, .04, True, False)
    both = (.07, .04, True, True)
    assert policy.predict([win, both], .07, .04, 'paired') == pytest.approx((1/3, 0.))
    assert policy.predict([win, loss], .07, .04, 'paired') == (0., 0.)
    assert policy.predict([both], .07, .04, 'paired') == (0., 0.)
    assert policy.predict([both], .07, .04, 'absolute') == (.25, 0.)
    assert policy.predict([win], .079, .052, 'paired')[1] == pytest.approx(1.)


def test_launch_is_held_out_until_complete():
    rows = [sample(10), sample(10), sample(11), sample(11, gap=.055), sample(12, 1102)]
    expected = [False, False, True, False, True]
    assert [x[0] for x in policy.replay(rows, [], 'paired')] == expected
    assert [x[0] for x in policy.replay(rows, [], 'reset')] == expected[:-1]+[False]
    assert [x[0] for x in policy.replay(rows, [], 'frozen')] == [False]*5
    rows[0]['legal'] = (True, False)
    assert [x[0] for x in policy.replay(rows, [], 'paired')][:3] == [False]*3


def test_reversed_labels_are_not_forecasts():
    prior = [(.07, .04, True, False), (.17, .14, False, True)]
    assert not policy.replay([sample(10)], prior, 'paired')[0][0]
    assert policy.replay([sample(10)], prior, 'rotated')[0][0]
    assert not policy.replay([sample(10)], prior, 'cold')[0][0]


def test_disjoint_practice_and_complete_history():
    data = read('results.json.gz')
    training = read('practice.json.gz')
    for archive in (training, data):
        for k, digest in archive['pins'].items():
            assert sha256(Path(k).read_bytes()).hexdigest() == digest
    assert data['practice'] == {'00': 21, '11': 12, '10': 8, '01': 1}
    ids = {r['id'] for r in training['rows']}
    assert len(ids) == 24
    prior = [(r['gap'], r['radius'], *r['legal']) for r in training['rows'] if 'legal' in r]
    for mode in ('continual', 'fixed', 'wait'):
        d = data[mode]
        assert not d['advance']
        panels = [{r['id'] for r in d['rows'] if r['panel'] == p} for p in (914, 1102)]
        assert len(panels[0]) == len(panels[1]) == 24
        assert len(ids | panels[0] | panels[1]) == 72
        for k, history in d['decisions'].items():
            assert [list(v) for v in policy.replay(d['rows'], prior, k)] == history
        for r, (_, _, _, seen) in zip(d['rows'], d['decisions']['paired'], strict=True):
            first = next(i for i, old in enumerate(d['rows']) if old['id'] == r['id'])
            assert seen == 42+sum(q['gap'] > .055 for q in d['rows'][:first])
    all_rows = data['continual']['stats']['all']
    assert all_rows['paired']['refits'] == 0
    assert all_rows['absolute']['stable'] == dict(total=169, gained=2, lost=1, miss_rescues=2)
    assert all_rows['rotated']['stable']['total'] == 170


def test_which_preparation_reveals_the_positive_pairs():
    from collections import Counter
    data = read('results.json.gz')
    def where_positive(prep, key):
        pairs = zip(data[prep]['rows'], data['continual']['rows'], strict=True)
        return Counter(tuple(before[key]) for before, moving in pairs if moving[key] == [False, True])
    assert where_positive('wait', 'legal') == {(False, False): 6, (True, True): 1, (False, True): 2}
    assert where_positive('wait', 'stable') == {(False, False): 6, (True, True): 1}
    assert where_positive('fixed', 'legal')[(False, True)] == 7
    assert where_positive('fixed', 'stable')[(False, True)] == 5
