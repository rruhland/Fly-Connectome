from pathlib import Path
import sys
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2326_one_attempt as O
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)

G,A,H,B,W = O.G,O.A,O.H,O.B,O.V
V = B.V


def pins(doc):
    assert all(_hash(Path(k))==v for k,v in doc['pins'].items())


def test_recorded_coverage():
    pins(_read(V.PLAN))
    s = V.report()
    assert s==_read(V.ROOT/'summary.json')
    assert not s['passed'] and s['joint_packets']==1947 and s['max_diff']<1.e-10
    for k,v,n in [('practice',3,10),('rapid',2,12),('drill',9,39)]:
        g = s['stats'][k]['fault']
        assert (g['visible'],g['n'])==(v,n)


def test_public_features():
    pins(_read(B.PLAN))
    d = B.load()
    assert d['q'].shape==(5544,32,5)
    # No samples past the preset arrival window and no simulator labels.
    for mode in G.MODES:
        a,valid = G.extract(d,mode)
        j = np.arange(32)>np.floor(d['eta'])[:,None]+1
        altered = {k:d[k].copy() for k in ('x','q','ref','eta')}
        for k in ('q','ref'):
            altered[k][j] = 99.
        b,ok = G.extract(altered,mode)
        np.testing.assert_array_equal(valid,ok)
        np.testing.assert_array_equal(a,b)
    pins(_read(G.PLAN))
    s = G.report()
    assert s==_read(G.ROOT/'summary.json')
    assert s['body'] and not s['direct']
    assert [v['order']['body']['first']['pairs'] for v in s['groups'].values()]==[150,369]
    assert all(v['order']['coarse']['first']['agreement']>.77 for v in s['groups'].values())


def test_rebuild_grades_and_search():
    s = A.report()
    pins(s)
    assert s==_read(H.ROOT/'summary.json')
    assert not s['passed'] and s['groups']['drill']['passed']
    for group,counts in [('rapid',[12,12,10,11]),('drill',[21,19,15,17])]:
        assert [s['groups'][group]['outcomes'][m]['curve'][-1] for m in G.MODES]==counts


def test_real_packet_only_readout():
    pins(_read(W.PLAN))
    assert list(W.labelled())==_read(W.DATA)
    s = W.report()
    assert s==_read(W.ROOT/'summary.json')
    assert not s['hybrid'] and not s['passed']
    assert s['groups']['drill']['fault']['hybrid']>.80
    assert s['groups']['rapid']['hidden']['body']<.55


def test_one_action_feedback():
    pins(_read(O.PLAN))
    s = O.report()
    assert s==_read(O.ROOT/'summary.json')
    assert not s['specific'] and not s['passed']
    assert s['results']['body']['panels']==[6,1]
    assert s['results']['binary']['panels']==[6,6]
    assert sum(v>10 for v in s['results']['binary']['orders'])==9
    # Alter every unchosen award and grade, require identical decisions.
    d = O.inputs()
    chosen = s['results']['body']
    mask = np.arange(6)[None,:]!=np.array(chosen['actions'])[:,None]
    d[3][mask] ^= True
    d[4][mask] = 1.-d[4][mask]
    actions,results = O.play('body',d,d[-1][0])
    assert actions==chosen['actions'] and results==chosen['panels']
