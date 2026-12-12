import numpy as np
from scripts.experimental import tt807_achieved_offset as G, tt808_flight_margin as D
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_offsets_targets_and_matched_controls():
    s = _read(G.ROOT/'summary.json')
    assert s['protocol']==_hash(G.PLAN) and not s['advance']
    assert np.shape(s['achieved'])==(960,3)
    assert G.R.stats(s['rows'])==s['pooled']
    assert len(s['rows'])==134 and sum(r['rim'] for r in s['rows'])==70
    assert all(r['rim'] or r['paid'] for r in s['rows'])


def test_depth_censors_unseen_wins_and_handles_misses_separately():
    u = np.ones(3)
    m = D.Margin()
    m.update(1.,u,None,True)
    assert m.read(1.,u)==1.
    m.update(1.,u,None,False)
    assert m.read(1.,u)>1.
    m = D.Margin()
    m.update(.25,u,None,False)
    assert m.read(.25,u)<.25
    s = _read(D.ROOT/'summary.json')
    assert s['protocol']==_hash(D.PLAN) and not s['advance']
    path = D.ROOT/'rows.json.gz'
    assert s['rows']==_hash(path)
    assert D.stats([r for r in _read(path) if r['panel']!='TT775'])==s['held']
