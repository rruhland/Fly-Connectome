from scripts.continual import support_score as s
from scripts.continual import support as b
import numpy as np


def test_no_trade_of_deep_wins():
    p = dict(all=dict(stable=[8,12,12],win=[9,12,7]),
             deep=dict(stable=[6,6,0],lost=[[],[0,1],list(range(6))]))
    assert not s.decision({'mock':p})
    p['deep']['lost'][1] = [0]
    assert s.decision({'mock':p})==['raised']


def test_reference_and_dimensions():
    r = s.report()
    assert r==b._read(b.ROOT/'results.json')
    assert not r['violations'] and r['eligible']==[]
    assert r['groups']['deep']['win']==[13,6,0]
    assert r['groups']['shallow']['win']==[5,9,7]
    assert r['groups']['all']['missing']==[0,0,1]
    with np.load(b.DATA) as d:
        assert d['u'].shape==(41,32,5)
        assert (abs(d['u'])<=.8).all()
        assert np.all(~d['stress']|d['win'][:,:,None])
