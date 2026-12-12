from pathlib import Path
import sys

import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,_limit))
from scripts.experimental import tt1981_option_limits as L, tt1983_arc_transfer as A, tt1984_motion_metric as M
sys.setrecursionlimit(_limit)
H = L.H


def check(p):
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())


def test_native_paths_and_movements():
    for role,n,saves in zip(H.ROLES,[32,34,39],[6,5,4],strict=True):
        root = H.ROOT/role
        check(_read(root/'protocol.json'))
        rows = _read(root/'summary.json')
        assert rows['protocol']==_hash(root/'protocol.json')
        assert rows['fixture']==_hash(root/'physical.npz')
        choices = _read(root/'options.json')
        assert choices['data']==_hash(root/'effects.npz')
        assert choices['source']==_hash(root/'summary.json')
        with np.load(root/'effects.npz') as f:
            legal = f['legal'].astype(bool)
        assert legal.shape==(n,14) and (~legal[:,0]).sum()==12
        np.testing.assert_array_equal(legal[:,0],[r['paid'] for r in rows['rows']])
        np.testing.assert_array_equal(legal[:,0],legal[np.arange(n),[r['program'] for r in choices['rows']]])
        assert (legal.any(1)&~legal[:,0]).sum()==saves
    check(_read(L.ROOT/'rates.json'))
    s = _read(L.ROOT/'summary.json')
    check(s)
    assert L.report()==s
    assert s['combined']==7 and s['combined27']==6 and s['saved']==s['lost']==2


def test_complementary_stroke_selection():
    check(_read(A.R.PLAN))
    s = _read(A.ROOT/'summary.json')
    check(s)
    assert s==A.report() and not s['passed']
    w = s['results']
    assert w['full']['held']['extra']==6
    assert w['learned']['held']['extra']==2 and w['random']['held']['extra']==0
    assert w['learned']['control']['online']['paid']==w['prior']['control']['online']['paid']==56


def test_metric_reconstruction_and_memory():
    check(_read(M.PLAN))
    s = _read(M.ROOT/'summary.json')
    assert s==M.report() and not (s['metric_pass'] or s['projection_pass'])
    assert s['trace']['raw']['legal']==[36,20]
    assert s['stats']['learned']['online']['paid']==53
    rows = s['trace']['raw']['changed']
    assert [r['launch'] for r in rows if r['paid']==[False,True]]==[10189,9601]
