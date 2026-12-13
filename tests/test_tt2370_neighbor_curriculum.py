import sys
from pathlib import Path
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2372_curriculum_audit as V
from scripts.experimental.tt4_transfer_trial import _hash,_read
sys.setrecursionlimit(limit)

C = V.C


def test_negative_memory_is_local_and_movement_specific():
    mem = C.Memory('cold',{})
    prior = np.zeros(2)
    a,b = np.eye(2)
    mem.observe(0,prior,np.array([a,b]),np.array([True,True]))
    mem.observe(1,a,np.array([a]),np.array([False]))
    assert mem.choose(.25*a,prior)[1]==0
    assert mem.choose(.5*a,prior)[1]==-1
    mem.observe(2,b,np.array([b]),np.array([True]))
    assert mem.choose(a,prior)[1]==2
    assert mem.choose(prior,prior)[1]==0


def test_lessons_and_disjoint_exam():
    with np.load(C.INPUT) as d:
        assert len(d['test'])==28 and set(d['held_launches']).isdisjoint(d['launches'])
        order = d['order']
        dist = C.cdist(d['x'],d['x'])
        for j,k in enumerate(order):
            earlier = np.r_[d['anchor'],order[:j]]
            assert dist[k,earlier].min()==dist[order[j:]][:,earlier].min()
    s = V.report()
    assert s==_read(V.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    assert not s['advance'] and not any(s['benefit'].values())
    assert s['later_launches']==22
    rows = [s['summary'][mode] for mode in C.MODES]
    assert [r['all']['first'] for r in rows]==[7,8,2,8,7,10]
    assert [r['all']['six'] for r in rows]==[17,18,13,14,16,17]
    assert [r['later']['won'] for r in rows]==[10,10,3,7,10,12]
    assert [r['later']['paired'] for r in rows]==[6,6,0,4,6,9]
    assert [r['earlier']['won'] for r in rows]==[30,29,13,40,28,46]
    assert rows[0]['retained']==30 and rows[0]['anchors']['paired']==6
    assert rows[0]['earlier']['lost']==21 and rows[0]['earlier']['saved']==5
