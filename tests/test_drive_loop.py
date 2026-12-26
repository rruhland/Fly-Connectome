import gzip
import json

import numpy as np
import pytest

from scripts.continual import drive_loop as run


def test_ages_ignore_undelivered_marks():
    def point(now,ts):
        return dict(obs=dict(now=now-.5,samples=ts),choice=True)
    tr = [point(1.,[None,dict(t=.98)]),point(1.07,[]),point(1.1,[dict(t=1.07),None])]
    assert list(run.ages(dict(trace=tr)))==pytest.approx([.02,.09,.03])
    with pytest.raises(AssertionError):
        list(run.ages(dict(trace=tr+[point(1.20,[])])))


def test_batch_uses_own_commands_and_stops():
    e = next(run.histories([],True))[0]
    p = np.array(e['r']['params'])
    a = np.repeat(e['x'][None],2,axis=0)
    a[1,1:,2::11] += 5.
    m = run.start(2)
    with run.runtime() as play:
        u,q = play(p,e,a,m,detail=True)
        with pytest.raises(ValueError):
            play(p,e,a[:,:,:-1],m)
    k,h = e['r']['start'],e['stop']
    assert np.array_equal(u[0,:k+1],u[1,:k+1])
    assert (u[0,k+1:]!=u[1,k+1:]).any() and not np.allclose(m[0],m[1])
    for i in range(2):
        np.testing.assert_allclose(q[i,:,:3],run.audit.archive.measured(p,u[i])[:-1,1:4],atol=1.e-9)
        assert (u[i,h:,1:4]==u[i,h-1,1:4]).all()
        assert np.max(abs(u[i,h-1,1:4]-u[i,h-2,1:4]))<=4


def test_nominal_entry_and_sign_controls():
    rows = json.loads(gzip.decompress((run.ROOT/'results.json.gz').read_bytes()))['rows']
    assert len(rows)==104
    for r in rows:
        a,b = [r['table'][k] for k in ('free','cap')]
        assert a['signs']==b['signs']
        if r['start'] is not None:
            assert b['end']<=4 and r['age'][-1]>.120-1/30
