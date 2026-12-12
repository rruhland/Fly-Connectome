from pathlib import Path
from scripts.experimental import tt1356_spin_delivery as D
from scripts.experimental.tt4_transfer_trial import _hash, _read

G = D.G


def test_mixed_streaks_and_native_receipts():
    p = _read(G.PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    s = _read(G.ROOT/'summary.json')
    w = _read(G.ROOT/'switch.json')
    assert w['protocol']==s['protocol']==_hash(G.PLAN)
    assert w['source']==_hash(G.ROOT/'prior.json')
    assert w['steps']==sum(pt['steps'] for pt in w['points'])==4412
    assert w['contacts']==sum(pt['contacts'] for pt in w['points'])==79
    state = p['start']
    for i in p['indices']:
        f = G.ROOT/f'prior-{i:02}.json.gz'
        g = _read(f)
        assert g['start']==state
        G.check_game(g)
        receipts = [pt for pt in w['points'] if pt['i']==i]
        assert len(receipts)==len(g['points'])
        assert all(pt['source']==_hash(f) for pt in receipts)
        assert receipts[-1]['count']['reason']=='arm_fault'
        assert receipts[-1]['count']['closing']==g['returns']==s['stats']['scores'][i]
        state = g['end']
    assert s['switches']['multiple']==[8,18] and s['switches']['repeated']==[2,8]
    assert s['stats']['median']==2.5 and s['rate']==1.


def test_measured_spin_groups():
    d = _read(D.ROOT/'summary.json')
    assert d['script']==_hash(Path(D.__file__))
    assert d['source']==_hash(G.ROOT/'summary.json')
    assert d['witness']==_hash(G.ROOT/'switch.json')
    assert d['matched']==D.matched() and len(d['matched'])==8
    assert D.inspect(G.ROOT)==d['mixed']
    assert D.inspect(G.M.ROOT)==d['control']
    g = d['mixed']['groups']
    assert g['all']==[17,29] and g['sidespin_20']==[3,3]
    assert g['reversal_10']==[1,3] and g['reversal_20']==[0,1]
    assert not d['passed'] and 'backspin_after_20' not in g
    assert D.reversal([18,0,30],[-18,0,31],10)==[True,False]
    assert D.reversal([18,0,30],[-18,0,-31],20)==[False,True]
