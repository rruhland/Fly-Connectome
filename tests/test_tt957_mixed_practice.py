from pathlib import Path
import numpy as np
from scripts.experimental import tt957_mixed_practice as B,tt958_live_edits as E
from scripts.experimental.tt4_transfer_trial import _read,_hash


def check(folder,role):
    p = _read(folder/'protocol.json')
    s = _read(folder/f'{role}.json')
    assert s['protocol']==_hash(folder/'protocol.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert len(p['deck']['assessment'])==len(s['files'])==24
    state = p['start']
    games = []
    for i,h in enumerate(s['files']):
        f = folder/f'{role}-{i:02}.json.gz'
        g = _read(f)
        assert h==_hash(f) and g['protocol']==s['protocol']
        assert g['start']==state and g['complete']
        assert g['points'][-1]['reason']=='arm_fault'
        assert B.G.S.match.verify_stream(g,p['deck'],i)==g['returns']
        B.G.check_families(g)
        state = g['end']
        games.append(g)
    assert [g['returns'] for g in games]==s['stats']['scores']
    assert s['stats']['zeros']==2 and s['stats']['median']==3
    assert sum(s['stats']['scores'])==s['coverage']['legal']==s['coverage']['answered']+1
    return games


def test_mixed_practice():
    p = _read(B.PLAN)
    s = _read(B.ROOT/'summary.json')
    assert s['report']==_hash(B.ROOT/'early.json')
    assert p['start']==_read(B.Y.ROOT/'early-23.json.gz')['end']
    for source in (B.Y,B.D,B.D.C):
        assert not set(p['deck']['fingerprints'].values()).intersection(
            _read(source.PLAN)['deck']['fingerprints'].values())
    games = check(B.ROOT,'early')
    assert sum(g['returns'] for g in games)==100
    assert s['failed']==dict(other=12,right=7,route=5)
    assert s['groups']==dict(other=83,right=17,route=17,early=7)
    for i,j,k,group in s['faults']:
        c = games[i]['points'][j]['credit'][k]
        assert not c['legal']
        assert group==next((v for v in ('early','right','route') if (c['eligibility'] or {}).get(v)),'other')


def test_pooled_live_edit():
    p = _read(E.PLAN)
    s = _read(E.ROOT/'summary.json')
    assert s['controls']==_hash(B.ROOT/'early.json') and s['report']==_hash(E.ROOT/'edit.json')
    assert p['start']==_read(B.PLAN)['start'] and p['deck']==_read(B.PLAN)['deck']
    assert p['selection']==int(np.argmax(p['scores']))==6
    axes = _read(E.U.PLAN)['axes']['previous']
    np.testing.assert_allclose(E.U.probes(axes)[6,:20],p['delta'])
    games = check(E.ROOT,'edit')
    assert sum(g['returns'] for g in games)==96
    assert len(s['changes'])==9 and s['net']==2 and s['lost']==0 and not s['advance']
    for v in s['changes']:
        i,j,k,t = (v[key] for key in ('i','j','k','t'))
        a = _read(B.ROOT/f'early-{i:02}.json.gz')['points'][j]
        b = games[i]['points'][j]
        assert a['actions'][:t]==b['actions'][:t]
        w = a['windows'][k]
        lead = E.V.cue(w)[0]
        assert v['direct'] and lead==v['lead']==w['t']-t
        assert w['pre'][-lead]==b['windows'][k]['pre'][-lead]
        assert v['legal']==[pt['credit'][k]['legal'] for pt in (a,b)]
        u = E.changed(np.array(a['actions'][t]),np.array(p['delta']),0)
        assert u.tolist()==b['actions'][t]


def test_low_practice():
    from scripts.experimental import tt959_low_feedback as T
    p,s = _read(T.PLAN),_read(T.ROOT/'summary.json')
    assert s['protocol']==_hash(T.PLAN) and s['fit']==_hash(T.ROOT/'fit.json.gz')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for k,v in s['result'].items():
        cases = [c for b in p['jobs'][k] for c in b['cases']]
        assert all(c['view'][2]<1.02 for c in cases)
        assert v['agree']==len(cases)
        assert [c['paid'] for c in cases]==[row[0] for row in v['rows']]
        assert T.W.score(v['rows'])==v['s']
    fit = _read(T.ROOT/'fit.json.gz')
    assert len(fit['history'])==3
    assert np.array(fit['history'][0]['paid']).shape==(22,25)
    assert s['result']['practice']['s']['net']==5 and not s['advance']
    held = T.W.score(sum([s['result'][k]['rows'] for k in ('older','high')],[]))
    assert held==dict(n=23,old=13,new=12,rev=10,lost=1,net=-1)


def test_chronological_reuse():
    from scripts.experimental import tt961_reuse as R
    p,s = _read(R.PLAN),_read(R.ROOT/'summary.json')
    assert s['protocol']==_hash(R.PLAN) and not s['advance']
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for role,r in s['result'].items():
        assert r['rows']=={k:R.stream(k,v,role) for k,v in p['trials'].items()}
        for v in r['rows'].values():
            assert v['actions'][0][0]==0
    assert s['result']['local']['net']==2 and s['result']['global']['net']==1


def test_low_course():
    from scripts.experimental import tt962_low_course as D
    p,s = _read(D.PLAN),_read(D.ROOT/'summary.json')
    assert s['protocol']==_hash(D.PLAN) and s['report']==_hash(D.ROOT/'early.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert s['advance'] and len(s['cues'])==18 and s['lost']==11
    assert p['start']==_read(B.ROOT/'early-23.json.gz')['end']
    state = p['start']
    count = 0
    for i,h in zip(D.IDS,_read(D.ROOT/'early.json')['files'],strict=True):
        f = D.ROOT/f'early-{i:02}.json.gz'
        g = _read(f)
        assert _hash(f)==h and g['start']==state and g['complete']
        assert B.G.S.match.verify_stream(g,p['deck'],i)==g['returns']
        D.check(g)
        count += g['points'][-1]['placements']['delivered'][-1]['near_contact'] is None
        state = g['end']
    assert count==10


def test_low_search_stopping():
    from scripts.experimental import tt963_low_capacity as A,tt965_early_low as D
    for m,n in ((A,0),(D,1)):
        p,s = _read(m.PLAN),_read(m.ROOT/'summary.json')
        assert s['protocol']==_hash(m.PLAN) and not s['advance']
        assert all(_hash(Path(f))==h for f,h in p['pins'].items())
        ok = []
        for i,(b,h) in enumerate(zip(p['jobs'],s['files'],strict=True)):
            f = m.path(i)
            z = _read(f)
            assert h==_hash(f) and z['protocol']==s['protocol']
            for r,c in zip(z['rows'],b['cases'],strict=True):
                assert r['c']==c and c['paid']==r['old']
                if not c['paid']:
                    q = r['lesson']
                    assert len(q['history'])==4
                    assert q['score']==sum(q.get('test',[]))
                    ok.append(q['score']>=9)
        assert len(ok)==11 and sum(ok)==n and s['agree']==s['n']==18
        assert len(s['lessons'])==n and s['solved']==n


def test_contact_effects():
    from scripts.experimental import tt964_short_exits as D
    p,s = _read(D.PLAN),_read(D.ROOT/'summary.json')
    assert s['protocol']==_hash(D.PLAN) and s['advance']==[4]
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows = []
    for i,(b,h) in enumerate(zip(p['jobs'],s['files'],strict=True)):
        f = D.path(i)
        z = _read(f)
        assert h==_hash(f) and z['protocol']==s['protocol']
        assert [r['c'] for r in z['rows']]==b['cases']
        rows.extend(z['rows'])
    assert all(r['c']['paid']==r['legal'][0] for r in rows)
    assert len(rows)==20 and sum(r['c']['slow'] for r in rows)==6
    y = np.array([r['legal'] for r in rows])
    assert (y<y[:,:1]).sum(0).tolist()==s['lost']==[0,2,2,1,0]
    assert y[[r['c']['slow'] for r in rows]].sum(0).tolist()==s['saved']==[0,2,0,2,4]
