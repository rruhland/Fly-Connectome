"""Check evidence cutoffs, donor segregation, and retrospective phase controls."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import witness_exchange as exchange
from scripts.continual import witness_exchange_phase as phase


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def test_causal_features():
    trace = read(exchange.src.path(0, 'carry'))[0]['trace'][16:]
    cut = next(i for i, t in enumerate(trace) if t['started'])
    x = exchange.public(trace, cut)
    assert x == exchange.public(trace[:cut+1], cut)
    assert x['optical'][-1] == 0 and exchange.public(trace, 9)['optical'][-1] == 1
    bad = deepcopy(trace[:cut+1])
    bad[-1]['obs']['samples'][0]['t'] += 1.
    with pytest.raises(AssertionError):
        exchange.public(bad, cut)


def test_pools_and_matching():
    content = read(exchange.ROOT/'results.json.gz')
    lookup = {r['seed']:r for r in content['rows']}
    donors = [lookup[s] for s in content['donors']]
    assert len(donors) == 14 and len(lookup) == 22
    for r in lookup.values():
        for tag in exchange.TIMES:
            p = r['pick'][tag]
            assert p == exchange.choices(r, donors, tag)
            assert all(donors[i]['group'] != r['group'] for i in p['external'])
            assert all(donors[i]['group'] == r['group'] and donors[i]['seed'] < r['seed']
                       for i in p['earlier'])
            assert sorted(p['matched']+p['opposite']) == p['external']
            assert all(i in p['external'] for k in ['arm', 'optical', 'public', 'far', 'privileged']
                       for i in p[k])


def test_losses_separate_from_pair_credit():
    assert exchange.metrics(1, [0, 1, 2, 3]).tolist() == [1.5, .75, .5, .25, 0, .25, .5, 0]
    assert exchange.metrics(2, [1]).tolist() == [1., 1., 0, 0, 0, 0, 0, 1.]


def test_delay_sign_and_no_wrap():
    x = np.arange(1, 5)[None, :, None]
    assert phase.shift(x, 1).ravel().tolist() == [0, 1, 2, 3]
    assert phase.shift(x, -2).ravel().tolist() == [3, 4, 0, 0]


def test_unshifted_identical():
    a, b = (read(exchange.ROOT/f'{name}.json.gz') for name in ['results', 'phase'])
    for record in (a, b):
        assert exchange.pins(map(Path, record['pins'])) == record['pins']
    for t, d in zip(a['rows'], b['rows'], strict=True):
        assert t['seed'] == d['seed']
        assert t['pick']['active']['external'] == d['donors']
        expect = np.array(t['runs']['active']['difference'])[d['donors']]
        np.testing.assert_array_equal(expect, np.array(d['n'])[-1, 2])
