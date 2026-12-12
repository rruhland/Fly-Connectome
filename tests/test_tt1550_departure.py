from pathlib import Path

import numpy as np

from scripts.experimental import tt1550_departure as teacher
from scripts.experimental import tt1551_transfer as transfer
from scripts.experimental import tt1552_early as early
from scripts.experimental import tt1553_velocity as velocity
from scripts.experimental import tt1554_demonstrations as demos
from scripts.experimental.tt4_transfer_trial import _hash, _read


def receipt(module):
    s = _read(module.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f,h in s['pins'].items())
    return s['rows']


def test_all_gaps_and_retries():
    source = _read(teacher.H.ROOT/'summary.json')['rows']
    rows = receipt(teacher)
    assert {r['prefix'] for r in rows} == {r['prefix'] for r in source if teacher.gap(r)}
    assert [r['jitter'] for r in rows if not r['offset']] == [16,16,6,16,0,9]
    assert [r['launch'] for r in rows if r['legal']] == [12733,10825,12399,5097,11125]
    for extra in (early,velocity):
        assert all(r['launch']==10022 and not r['legal'] for r in receipt(extra))


def test_knots_reproduce_bounded_commands():
    with np.load(teacher.DATA) as f:
        step,low,high = f['limits'][:,:5]
        for i,x in enumerate(f['x']):
            ref = f['ref'][i]
            u = teacher.motion(x,ref,f['limits'],f['coef'],[f['original'][i],f['chosen'][i]])
            np.testing.assert_array_equal(u,f['drives'][i])
            assert np.max(abs(u)) <= .8
            target = ref[:5] + np.cumsum(u*step,axis=1)
            np.testing.assert_allclose(target,np.clip(target,low,high),rtol=0,atol=1.e-12)


def test_paired_budget_and_source_exclusion():
    rows = receipt(transfer)
    for r in rows:
        assert r['launch'] not in r['sources']
        y = np.array(r['legal'])
        assert y.shape==(2,16)
        assert [r['cold'],r['warm']]==y.any(1).tolist()
        assert r['direct']==y[1,0]
        assert r['cross']==y[1,:len(r['sources'])].any()
    assert len(rows)==73
    for group,expected in ((rows[:25],[2,11,5,15]),(rows[25:],[1,6,13,14])):
        assert [sum(r[k] for r in group) for k in ('direct','cross','cold','warm')] == expected


def test_public_demonstrations():
    report = _read(teacher.ROOT/'reissue.json')
    assert _hash(demos.DATA)==report['data']
    assert _hash(Path(demos.__file__))==report['runner']
    assert _hash(teacher.ROOT/'summary.json')==report['source']
    with np.load(demos.DATA) as f:
        assert set(f.files)=={'x','q0','ref0','tick','q','ref','u'}
        assert f['u'].shape==(report['n'],5)
        assert sum(f['tick']==0)==len(report['rows'])==5
        np.testing.assert_array_equal(f['q'][f['tick']==0],f['q0'][f['tick']==0])
        assert all(np.isfinite(f[k]).all() for k in f.files)
