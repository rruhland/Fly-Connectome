from pathlib import Path
import sys
import numpy as np

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(4000, _limit))
from scripts.experimental import tt1800_deep_pulses as A, tt1801_deep_elbow as B
from scripts.experimental.tt4_transfer_trial import _hash, _read
sys.setrecursionlimit(_limit)


def checked(module, score):
    s = _read(module.ROOT/'summary.json')
    assert s['protocol'] == _hash(module.PLAN)
    assert s['data'] == _hash(module.DATA)
    assert all(_hash(Path(f)) == h for f,h in _read(module.PLAN)['pins'].items())
    with np.load(module.DATA) as data:
        y = data['legal']
    assert [np.flatnonzero(x).tolist() for x in y] == [r['wins'] for r in s['rows']]
    rapid = np.array([r['panel'] != 'tt1391' for r in s['rows']])
    assert s['stats'] == dict(all=score(y),rapid=score(y[rapid]))
    return s['rows'], y


def test_all_historical_deep_cuts_and_ordinary_exits():
    rows, y = checked(A,A.stats)
    assert y.shape == (9,91)
    expected = {}
    for source in A.SOURCES:
        for r in _read(source.ROOT/'summary.json')['rows']:
            point = A.S.D.read(Path(r['f']))['points'][r['point']]
            depth = -point['placements']['delivered'][r['leg']]['near_bounce']['ball'][1]
            if depth >= 1.10:
                expected[r['prefix']] = depth
    assert len(rows) == len(expected)
    for r, paid in zip(rows, y[:,0], strict=True):
        assert r['depth'] == expected[r['prefix']]
        c = r['check']
        assert c['expected'] == c['paid'] == paid
        assert max(c['exit'], c['joints']) < 1.e-7
    assert A.stats(y)['signed_joint'] == [[0,0,2,0,0], [0]*5]


def test_repeated_elbow_timing_with_and_without_shoulder():
    rows, y = checked(B,B.grade)
    previous = _read(A.ROOT/'summary.json')['rows']
    assert [r['prefix'] for r in rows] == [r['prefix'] for r in previous]
    assert y.shape == (9,len(B.OPTIONS))
    idx = [0,B.OPTIONS.index((4,.32,0.)),B.OPTIONS.index((7,.48,0.))]
    with np.load(A.DATA) as d:
        np.testing.assert_array_equal(y[:,idx],d['legal'][:,[0,73,53]])
    x = [-.12,-.54,1.04,.2,-4.35,-.31]
    np.testing.assert_array_equal(B.moves(x)[idx],A.moves(x)[[0,73,53]])
    assert not B.moves(x)[:,:,[0,3,4]].any()
