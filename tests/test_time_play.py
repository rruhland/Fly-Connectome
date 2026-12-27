"""CL1824. Prospective sets, independent active trajectories, paired evaluation."""
from pathlib import Path

import numpy as np

from scripts.continual import time_play_score as score
from scripts.continual.time_play import INDEX, ROOT, ROLES, curves, profile


def test_arm_distribution():
    assert len(INDEX)==24 and len(set(INDEX))==len(INDEX)
    for i in INDEX:
        assert np.shape(curves(i))==(2,3,9)
        assert not (i>=12 and score.study.group(i)%2)
        if i>=20:
            assert profile(i)[4] is None
        if 12<=i<20:
            assert (curves(i)[0][0][1]<0)==(i%4<2)
    for start,stop in ((0,12),(12,20)):
        assert sum(profile(i)[4]<.7 for i in range(start,stop))==(stop-start)//2


def test_all_holds_and_changes():
    rows = [r for g in range(6) for r in score.pair.read(ROOT/f'check-{g}.json.gz')['rows']]
    assert tuple(r['i'] for r in rows)==INDEX
    for r in rows:
        assert all(not x['removed'] for x in r['proof'].values())
        if r['i']>=20:
            data, = score.pair.read(score.study.path(r['i'],'erase'))
            assert not any(x['started'] for x in data['trace'])
        else:
            assert r['landing']['first'] is None
            for k in ROLES:
                assert r[k]['n']==r[k]['phases'][6] and r[k]['high']==r[k]['high_phases'][6]
                assert r[k]['floor']==min(r[k]['phases']) and r[k]['height']>=r[k]['n']


def test_pairing_and_decomposition():
    d = score.pair.read(ROOT/'results.json.gz')
    assert score.src.pins(list(map(Path,d['pins'])))==d['pins']
    for k in ROLES:
        z = d['stats']['all'][k]
        assert z['n']==d['stats']['broad'][k]['n']+d['stats']['desk'][k]['n']
        assert z['high']==d['stats']['weak'][k]['high']+d['stats']['lively'][k]['high']
        for ref,row in d['diff'][k].items():
            x = np.subtract(z['scores'],d['stats']['all'][ref]['scores'])
            np.testing.assert_array_equal(x,row['delta'])
            assert x.sum()-max(x)==row['omit_best']
