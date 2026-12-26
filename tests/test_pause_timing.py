import json

import numpy as np
import pytest

from scripts.continual import pause_timing as audit


@pytest.fixture(scope='module')
def records():
    return json.loads((audit.ROOT/'results.json').read_bytes())


def test_reproduce_archive_and_hashes(records):
    assert audit.run() == {k:v for k,v in records.items() if k != 'cpu'}


@pytest.mark.parametrize('g,age,shutter', [(0,.040,.031), (1,.060,.046)])
def test_exposure_clock_matches_profile(g, age, shutter):
    first, a = audit.setup(g, False)
    second, b = audit.setup(g, True)
    assert a['side_f'] != b['side_f'] and first.gain != second.gain
    expected = .05-age + np.arange(-5,6)*shutter/11
    np.testing.assert_allclose(first.exposure(.05), expected, atol=1.e-12)
    np.testing.assert_allclose(second.exposure(.05), expected, atol=1.e-12)


def test_hidden_reference_is_already_changing(records):
    for key, counts in [('cl1624_swept_support',[11,6,11,11,6,10,10,11]),
                        ('cl1626_pause_match',[5,4,11,8,3,3,7,8])]:
        cases = [r for r in records[key]['rows'] if r['kind'] == 'hidden']
        refs = [r['refs']['motion'] for r in cases]
        assert [v['after_zero'][-1] for v in refs] == counts
        assert all(v['after_zero'][0] == 0 for v in refs)
        assert all(max(v['last_exposure']) < v['stamps'][-1] < v['stamp'] <= v['read']
                   for v in refs)
        for kind in ('drop', 'retreat', 'hidden'):
            assert records[key]['exposure']['motion'][kind]['last_after_zero'] == 8


def test_guard_relock_and_remaining_time(records):
    a, b = (records[k] for k in ('cl1624_swept_support','cl1626_pause_match'))
    assert a['stats']['full']['one_interval'] == 8
    assert b['stats']['both']['fifty_ms'] == 0
    assert b['stats']['local']['fifty_ms'] == 1
    stale = [r for r in b['rows'] if 'raw_intersection' in r['crossed']]
    assert len(stale) == 6
    assert all(r['kind'] == 'abort' and r['times']['ready'] < .48 < r['times']['research']
               for r in stale)
    assert b['exclude_crossed']['raw_intersection']['counts'] == [8,5,6,69]
    for k in ('checked_intersection', 'local_intersection'):
        assert b['exclude_crossed'][k] == b['stats'][k]
    assert b['exclude_crossed']['rotated_intersection']['counts'] == [0,0,0,88]
