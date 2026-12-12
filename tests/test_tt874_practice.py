from pathlib import Path
import numpy as np
from scripts.experimental import tt874_right_transfer as R, tt875_wide_faults as W
from scripts.experimental import tt876_high_departure as F, tt877_growing_skill as G
from scripts.experimental.tt4_transfer_trial import _read,_hash


def _records(m):
    p = _read(m.PLAN)
    s = _read(m.ROOT/'summary.json')
    assert _hash(m.PLAN)==s['protocol']
    for k,r in s['results'].items():
        state = dict(p['start'],lessons=[] if k=='cold' else p['lessons'])
        for i,h in enumerate(r['files']):
            f = m.ROOT/f'{k}-{i:02}.json.gz'
            assert h==_hash(f)
            z = _read(f)
            assert z['start']==state and z['protocol']==s['protocol']
            assert z['point']['card']==p['cases'][i]['card']
            assert z['point']['shot']==p['cases'][i]['shot']
            assert z['point']['closing_count']==r['scores'][i]
            state = z['end']
        assert sum(r['scores'])==r['total']==r['coverage']['answered']
    return s


def test_right_transfer():
    p = _read(R.PLAN)
    state = _read(R.T.LAST)['end']
    assert p['lessons']==[[(R.FLIP*x).tolist(),i,y] for x,i,y in state['lessons']]
    s = _records(R)
    assert not s['transfer'] and not any(s['advance'].values())
    assert [s['results'][k]['total'] for k in R.ROLES]==[49,45,42,35]
    assert s['paired']['carry']['loss']==2 and not s['paired']['carry']['gain']


def test_wide_teacher():
    s = _read(W.ROOT/'summary.json')
    assert s['advance'] and s['sides']==['left'] and s['protocol']==_hash(W.PLAN)
    rows = []
    for i,h in enumerate(s['files']):
        assert _hash(W.path(i))==h
        z = _read(W.path(i))
        assert z['protocol']==s['protocol'] and z['case']==W.material(i)['case']
        assert z['replay']['commands']==W.digest_json(z['tape'])
        rows.append(z)
    assert W.T.stats(rows)==s['stats']['all'] and s['stats']['all']['save']==9
    assert s['stats']['left']['save']==7 and s['stats']['right']['save']==1


def test_precontact_forecast():
    s = _read(F.ROOT/'summary.json')
    assert s['protocol']==_hash(F.PLAN) and not s['advance']
    flagged = [r for r in s['rows'] if r['estimate'] and r['estimate']['net']>1.35 and r['estimate']['depth']>1.31]
    assert sum(r['paid'] for r in flagged)==s['paid']==15
    assert sum(r['reason']=='long_past_endline' for r in flagged)==s['detected']==4


def test_third_skill():
    s = _records(G)
    assert not s['advance'] and s['paired']['changes'][0]['paid']==[False,False]
    assert s['results']['prior']['scores']==s['results']['carry']['scores']
    assert s['results']['carry']['movements'][2]==[1,0]
    state = _read(G.LAST)['end']
    a,b = G.Memory('prior',state),G.Memory('carry',state)
    key = np.asarray(state['lessons'][0][0])
    assert a.choose(key)['rate']==b.choose(key)['rate'][:2]
    b.update(dict(clock=None,route=dict(key=key.tolist(),use=2)),True)
    assert b.choose(key)['rate'][2]==.75
    assert len(a.state()['lessons'])+1==len(b.state()['lessons'])


def test_forced_use_matches_entire_left_subset():
    from scripts.experimental import tt878_unused_movement as U
    s = _read(U.ROOT/'summary.json')
    p = _read(U.PLAN)
    assert s['protocol']==_hash(U.PLAN)
    cases = sorted(sum(p['jobs'],[]),key=lambda c:c['idx'])
    assert len(cases)==28 and not s['capacity'] and not s['replace']
    assert s['overall']==U.W.stats(s['rows'])
    assert s['overall']['legal']==[19,19] and s['overall']['gain']==[0,3]
    for c,r in zip(cases,s['rows'],strict=True):
        f = U.ROOT/f"trial-{c['idx']:02}.json.gz"
        assert _hash(f)==r['file']
        z = _read(f)
        assert z['case']==c and z['protocol']==s['protocol']
        assert z['replay']['commands']==U.W.digest_json(z['tape'])
        pt = _read(U.source(c['parent']))['point']
        w = pt['windows'][c['leg']]
        assert w['ticks'][0]==z['history'][0] and w['t']==c['t']
        assert r['legal']==[pt['credit'][c['leg']]['legal'],z['replay']['legal']]
