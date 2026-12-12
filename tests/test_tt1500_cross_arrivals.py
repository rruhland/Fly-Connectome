from pathlib import Path
import numpy as np
from scripts.experimental import tt1500_cross_arrivals as T, tt1501_paired_policy as V
from scripts.experimental import tt1502_spinning_transfer as L, tt1503_spinning_audit as W
from scripts.experimental import tt1504_coverage as C, tt1505_live_servo as S
from scripts.experimental.tt4_transfer_trial import _hash,_read


def summary(m):
    s = _read(m.ROOT/'summary.json')
    assert s['protocol']==_hash(m.PLAN)
    return s


def test_stability_and_distinct_arrivals():
    paths,demos,rows = T.library()
    assert len(demos)==76 and demos==_read(T.PLAN)['demos']
    with np.load(T.LIB) as f:
        np.testing.assert_array_equal(f['paths'],paths)
    s = summary(T)
    assert T.stats(demos,rows,s['legal'])==s['stats']
    assert len(s['stats']['paired'])==14 and not s['stats']['passed']
    for a in s['stats']['paired']:
        assert not any(T.exclude(rows[a['i']],rows[j]) for j in a['near'])
        assert len({rows[j]['launch'] for j in a['near']})==8


def test_excluded_launch_credit_and_paths():
    rows = _read(T.R.B.ROOT/'summary.json')['rows']
    demos = _read(T.PLAN)['demos']
    y = np.array(summary(T)['legal'])
    s = summary(V)
    assert s['source']==_hash(T.ROOT/'summary.json')
    assert s['passed'] and s['stats']['all']['legal']==[24,31,33,24,24,32]
    for i,p in enumerate(s['picks']):
        assert all(not k or not T.exclude(rows[i],rows[demos[k-1]['source']]) for k in p)
    # Poison every row and candidate arising from the same launch.
    for j,r in enumerate(rows):
        if T.exclude(rows[0],r):
            y[j] = ~y[j]
            rows[j]['paid'] = not rows[j]['paid']
    for j,d in enumerate(demos):
        if T.exclude(rows[d['source']],rows[0]):
            y[:,j] = ~y[:,j]
    assert V.evaluate(rows,demos,y)['picks'][0]==s['picks'][0]


def test_fresh_panel_and_deployment_readout():
    s = _read(W.ROOT/'summary.json')
    assert s['protocol']==_hash(L.PLAN) and s['audit']==_hash(Path(W.__file__))
    p = _read(L.PLAN)
    assert len(p['indices'])==12
    with np.load(L.BANK) as f:
        bank = dict(f)
    sets = []
    for role in W.ROLES:
        games,v = W.collect(role)
        assert v==s[role]
        for g in games:
            for pt in g['points']:
                assert not pt['credit'] or not (pt['credit'][0]['eligibility'] or {}).get('history_action')
        sets.append(games)
    assert W.compare(*sets)==s['visits']
    for r in _read(T.R.B.ROOT/'summary.json')['rows']:
        assert str(r['launch']) not in p['deck']['fingerprints']
        pt = T.D.read(Path(r['f']))['points'][r['j']]
        t = pt['windows'][r['k']]['ticks'][0]
        choice = L.pick(bank,p['fixed'],t['x'],t['q'])
        assert choice==V.choose(np.array(r['feature']),bank['x'],bank['y'],bank['stable'])[1]
    assert s['matched']==6 and s['net']==0 and not s['passed']


def test_direct_servo_and_history_scores():
    s = summary(C)
    assert s['data']==_hash(C.DATA)
    with np.load(C.DATA) as f:
        assert len(f['state'])==len(s['rows'])==8
    assert s['legal']==[1,1,2,3,2,3]
    for r in s['rows']:
        assert len(r['sequence'])==76
        b = r['paid_by_rule']
        assert b[1]==([r['paid']]+r['sequence'])[r['library']]
        for k in (0,1):
            assert len(r['laws'][k])==32
            assert b[3+2*k]==([r['paid']]+r['laws'][k])[r['picks'][k]]


def test_low_defense_standard():
    from scripts.experimental import tt1522_standard_defense as D
    s = _read(D.ROOT/'replay.json.gz')
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    assert s['row']['exact'] and s['row']['launch']==14802
    assert s['row']['before']['answered']==s['row']['after']['stats']['answered']==0


def test_physical_target_games_and_new_assignments():
    from scripts.experimental import tt1506_servo_limits as U, tt1507_new_target as N
    prior, fresh = [_read(p)['deck']['fingerprints'] for p in (L.PLAN,N.PLAN)]
    assert set(prior).isdisjoint(fresh) and set(prior.values()).isdisjoint(fresh.values())
    assert _hash(N.FOLDER/'policy.npz')==_hash(U.ROOT/'target/policy.npz')
    metrics = L.F.L.metrics
    for folder,total in [(U.ROOT/'target',22),(U.ROOT/'servo',19),(N.FOLDER,25)]:
        s = _read(folder/'summary.json')
        new = folder==N.FOLDER
        assert s['protocol']==_hash(folder/'protocol.json')
        assert (s['net'],s['passed'])==((0,False) if new else (2,True))
        assert s['prior']['replay']==_hash((folder/'replay' if new else W.ROOT)/'prior.json')
        assert s['changed']['replay']==_hash(folder/'replay/fixed.json')
        assert s['changed']['stats']['total']==s['changed']['answered']==total
        visits,games = [],[]
        for i,h in enumerate(_read(folder/'fixed.json')['files']):
            f = folder/f'fixed-{i:02}.json.gz'
            assert _hash(f)==h
            g = _read(f)
            assert g['complete'] and (not i or g['start']==games[-1]['end'])
            games.append(g)
            for j,pt in enumerate(g['points']):
                for k,c in enumerate(pt['credit']):
                    pick = (c['eligibility'] or {}).get('wing_servo',0)
                    if pick:
                        assert k and pt['credit'][k-1]['legal']
                        visits.append((i,j,k,pick,c['legal']))
        assert len(games)==12
        assert visits==[(v['i'],v['j'],v['k'],v['choice'],v['paid']) for v in s['visits']]
        assert metrics.summarize(metrics.records(games))==s['changed']['switches']
        assert sum(len(p['actions']) for g in games for p in g['points'])==s['changed']['commands']
        if new:
            assert s['changed']['stats']==s['prior']['stats']
            assert len(visits)==1 and s['changed']['switches']['repeated']==[4,9]


def test_fresh_continuations_coverage_and_replay():
    from scripts.experimental import tt1508_all_replies as E
    s = summary(E)
    assert _hash(E.DATA)==s['data']
    with np.load(E.DATA) as f:
        assert len(f['state'])==len(f['received'])==len(s['rows'])==25
    assert len({r['prefix'] for r in s['rows']})==25
    assert s['legal']==[13,12,3,12,5,12]
    assert s['lost'][3]==1 and s['saved'][3]==0
    faults = [r for r in s['rows'] if not r['paid']]
    assert len(faults)==12
    assert sum(r['family']=='other' for r in faults)==8
    for r in s['rows']:
        a,b = r['laws']
        assert len(a)==len(b)==32 and len(r['sequence'])==76
        assert r['paid_by_rule'][3]==([r['paid']]+a)[r['picks'][0]]
    assert sum(any(r['sequence']+sum(r['laws'],[])) for r in faults)==6
