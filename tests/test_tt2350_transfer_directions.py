import sys

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
import numpy as np
from scripts.experimental import tt2355_shot_concentration as M
from scripts.experimental.tt4_transfer_trial import _read
sys.setrecursionlimit(limit)

V,C,D = M.V,M.C,M.D


def test_directed_practice():
    s = C.H.report()
    assert s==_read(C.H.ROOT/'summary.json') and not s['passed']
    groups = list(s['result'].values())
    assert [r['failed'] for r in groups]==[106,246]
    assert [sum(r['scores'][m]['three'] for r in groups) for m in D.MODES]==[42,52,33,10,19,6]
    with np.load(D.DATA) as f:
        delta = f['moves']-f['start'][:,:,None,None,:]
        np.testing.assert_allclose(delta[:,:,0],-delta[:,:,3],atol=1.e-12)
        np.testing.assert_allclose(np.linalg.norm(delta[:,:,0],axis=-1),
                                   np.linalg.norm(delta[:,:,5],axis=-1),atol=1.e-12)
        assert f['valid'].sum()==353


def test_source_exclusion_and_fixed_transfer():
    s = V.report()
    assert s==_read(V.ROOT/'summary.json') and not s['practice'] and not s['single']
    assert (s['bank'],s['transfer'],s['paired'])==(329,230,135)
    with np.load(C.BANK) as f:
        y = f['paid'].copy()
        y[:,1:][f['own']] = False
        top,ids = C.select(y,f['shifts'],f['own'])
        assert top==f['top'] and np.array_equal(ids,f['chosen'])
    assert [r['new']['n'] for r in s['groups'].values()]==[6,9]


def test_arrival_concentration():
    s = M.report()
    assert s==_read(M.ROOT/'summary.json')
    assert sum(s['paired'])==186 and sum(v>0 for v in s['paired'])==5
    assert s['metrics']['at_least_three']['observed']==48
    assert [sum(a) for a in zip(*s['distinct'])]==[42,48,33,10,19,6]
