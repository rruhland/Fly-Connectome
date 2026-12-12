from pathlib import Path
import numpy as np
from scripts.experimental import tt969_mixed_offset as M,tt970_pose_coach as T
from scripts.experimental import tt971_early_posture as Q,tt972_low_replay as H
from scripts.experimental import tt973_front_transfer as V,tt974_front_trigger as A
from scripts.experimental.tt4_transfer_trial import _read,_hash
from scripts.experimental.tt19_view_full_game import digest_json


def enrolled(m):
    p = _read(m.PLAN)
    s = _read(m.ROOT/'summary.json')
    assert s['protocol']==_hash(m.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p,s


def test_mixed_validation():
    p,s = enrolled(M)
    assert p['start']==_read(M.F.ROOT/'early-23.json.gz')['end']
    assert p['policy']==_read(M.U.ROOT/'summary.json')['policy']
    assert len(p['deck']['assessment'])==24
    assert not set(p['deck']['fingerprints'].values()).intersection(
        _read(M.F.PLAN)['deck']['fingerprints'].values())
    for role,total in zip(M.ROLES,[118,104],strict=True):
        f = M.ROOT/f'{role}.json'
        v = _read(f)
        assert _hash(f)==s['results'][role]
        state = p['start']
        scores = []
        for i,h in enumerate(v['files']):
            f = M.ROOT/f'{role}-{i:02}.json.gz'
            g = _read(f)
            assert _hash(f)==h and g['protocol']==s['protocol'] and state==g['start']
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert M.G.S.match.verify_stream(g,p['deck'],i)==g['returns']
            M.G.check_families(g)
            scores.append(g['returns'])
            state = g['end']
        assert len(scores)==24 and np.median(scores)==4 and min(scores)==1
        assert sum(scores)==total==v['coverage']['answered']
    assert len(s['changes'])==17 and s['net']==2 and not s['retain']
    assert sum(c['step']==10 for c in s['changes'])==16


def test_search_preparation():
    p,s = enrolled(T)
    q,r = enrolled(Q)
    assert len(p['jobs'])==10 and s['solved']==[5] and not s['advance']
    assert q['cases']==[1,3,7,8] and r['touch']==q['cases'] and r['won']==[3,8]
    for i,h in enumerate(s['files']):
        f = T.path(i)
        z = _read(f)
        assert h==_hash(f) and z['protocol']==s['protocol']
        assert bool(i in q['cases'])==(not any(v['touch'] for v in z['history']))
        if i in q['cases']:
            f = Q.path(i)
            z = _read(f)
            assert r['files'][str(i)]==_hash(f) and z['protocol']==r['protocol']
            assert z['start']+len(z['posture'])==_read(T.U.path(i))['start']
            assert any(v['touch'] for v in z['history'])
        if 'confirm' in z:
            assert z['confirm']['legal'] and z['confirm']['commands']==digest_json(z['tape'])


def test_native_teacher_verification():
    p,s = enrolled(H)
    assert set(s['clean'])=={3,5,8}
    for c in p['cases']:
        f = H.path(c['i'])
        v = _read(f)
        assert _hash(f)==s['files'][str(c['i'])] and v['protocol']==s['protocol']
        assert v['clear'] and v['answered'] and not v['report']['penetration_samples']
        assert v['report']['nearest']['signed_m']>.015
        assert v['case']==c and v['contact']['side']==1
        ref = _read(Path(c['f']))
        assert any(e['side']==1 and e['kind']=='legal_return' and
                   digest_json(v['events'][:j+1])==ref['confirm']['events']
                   for j,e in enumerate(v['events']) if e['kind']=='legal_return')


def test_other_front_approaches():
    p,s = enrolled(V)
    assert len(p['jobs'])==13 and s['advance'] and not s['accel']
    assert {c['i'] for c in p['jobs']}.isdisjoint(r['i'] for r in p['prior'])
    results = []
    for i,h in enumerate(s['files']):
        f = V.path(i)
        r = _read(f)
        assert h==_hash(f) and r['c']==p['jobs'][i] and r['protocol']==s['protocol']
        for raw,lesson in zip(r['raw'],p['prior'],strict=True):
            assert raw['commands']==digest_json(lesson['tape'])
        for z in r['results'].values():
            choices = sum((u['legal'] for u in z['history']),[])
            assert z['first']==(choices+[True]).index(True)+1
            if 'tape' in z:
                assert z['confirm']['commands']==digest_json(z['tape'])
        results.append(r['results'])
    for key in ('cold','prior'):
        assert s['stats'][key]['wins']==sum(r[key].get('confirm',{}).get('legal',False) for r in results)
    assert s['saved']==s['raw']==4 and s['wins']==8


def test_left_trigger():
    p,s = enrolled(A)
    for i,h in enumerate(s['files']):
        f = A.path(i)
        r = _read(f)
        assert h==_hash(f) and r['protocol']==s['protocol'] and r['case']==p['jobs'][i]
        fire = next((t for t,v in enumerate(r['history'],r['t0']) if A.trigger(v['x'])),None)
        assert fire==r['fire']
        if fire is not None:
            j = fire-r['t0']
            expected = p['prior'][1]['tape']
            assert r['tape'][j:j+len(expected)]==expected[:len(r['tape'])-j]
    assert s['hits']==3 and s['extra']==0 and s['advance']


def test_mixed_trigger():
    from scripts.experimental import tt975_low_mixed as C
    p,s = enrolled(C)
    assert len(p['jobs'])==36 and sum(c['left'] for c in p['jobs'])==17
    assert p['prior']==_read(A.PLAN)['prior'] and p['target']==_read(A.PLAN)['target']
    rows = []
    for i,h in enumerate(s['files']):
        f = C.path(i)
        v = _read(f)
        assert _hash(f)==h and v['protocol']==s['protocol'] and v['case']==p['jobs'][i]
        fire = next((t for t,r in enumerate(v['history'],v['t0']) if A.trigger(r['x'])),None)
        assert fire==v['fire']
        c = v['case']
        assert c['left']==(fire is not None)
        rows.append([c['left'],c['paid'],v['shift'],v['paid']])
    assert rows==s['rows'] and s['saved']==s['lost']==4
    assert not s['advance'] and s['hits']==8 and s['extra']==0
