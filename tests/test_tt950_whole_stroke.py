from pathlib import Path
import numpy as np

from scripts.experimental import tt950_whole_stroke as T
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_direct_early_proposals():
    p = _read(T.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    fit = _read(T.W.ROOT/'fit.json.gz')
    missed = np.flatnonzero(~np.hstack([h['paid'] for h in fit['history']]).any(1))
    assert p['hard']==missed.tolist() and len(missed)==9
    s = _read(T.ROOT/'summary.json')
    assert s['protocol']==_hash(T.PLAN)
    rows,ids = [],[]
    for i,b in enumerate(p['jobs']):
        f = T.path(i)
        assert s['files'][i]==_hash(f)
        z = _read(f)
        assert z['protocol']==s['protocol']
        pt = T.A.episode(b['job'])
        for r,c in zip(z['rows'],b['cases'],strict=True):
            assert c['paid']==r['paid']==pt['credit'][c['k']]['legal']
            assert len(r['noise'])==24 and len(r['ids'])==len(r['mix'])==len(r['reuse'])
            ids.append(pt['card']['id'])
            rows.append(r)
    assert len(rows)==29 and [r['idx'] for r in rows]==list(range(29))
    for r in rows:
        assert r['ids']==[v['idx'] for v in rows if v['paid'] and ids[r['idx']]!=ids[v['idx']]]
    n = sum(r['anchor']==r['paid'] for r in rows)
    saved = sum(any(rows[k][name][j] for name in ('mix','noise','reuse')
                    for j in range(len(rows[k][name]))) for k in missed)
    assert n==s['agreement'] and saved==s['stats']['hard']['available']
    assert s['advance']==(n>=28 and saved>=6)


def test_whole_stroke_teaching():
    from scripts.experimental import tt951_full_window_coach as A
    p,s = _read(A.PLAN),_read(A.ROOT/'summary.json')
    assert p['overrun']==[[6,23,61],[20,13,81]]
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert _hash(A.PLAN)==s['protocol']
    saved,robust,labels = [],[],[]
    for i,h in enumerate(s['files']):
        f = A.path(i)
        z = _read(f)
        assert h==_hash(f) and z['protocol']==s['protocol']
        for r in z['rows']:
            labels.append(r['paid']==r['observed'])
            assert ('lesson' in r)==(r['idx'] in p['hard'])
            if 'lesson' in r:
                q = r['lesson']
                assert len(q['history'])==4 and np.shape(q['drive'])==(32,5)
                assert q['legal']==any(any(t['legal']) for t in q['history'])
                if q['legal']:
                    saved.append(r['idx'])
                    if q['repeats']>=6:
                        robust.append(r['idx'])
    assert sum(labels)==s['agreement']==29 and not s['advance']
    assert s['saved']==saved and len(saved)==8 and robust==s['robust']==[24]


def test_reliability_comparison():
    from scripts.experimental import tt952_tolerant_coach as A
    p,s = _read(A.PLAN),_read(A.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert _hash(A.PLAN)==s['protocol']
    assert s['advance'] and (s['when'],s['which'])==('early',1)
    assert s['counts']==dict(early=[3,5],onset=[1,3])
    for i,(c,h) in enumerate(zip(p['cases'],s['files'],strict=True)):
        f = A.path(i)
        z = _read(f)
        assert _hash(f)==h and z['c']==c and z['protocol']==s['protocol']
        for key,r in z['rows'].items():
            assert r['score']==s['scores'][key][i]
            if r['n']:
                np.testing.assert_allclose(r['drives'][0],r['lesson']['drive'])
                assert r['index']==np.argmax(np.sum(r['train'],axis=1))
                assert r['score']==np.sum(r['test'],axis=1).tolist()
                assert np.shape(r['test'])==(2,12) and np.shape(r['train'])==(r['n'],6)
            else:
                assert not r['lesson']['legal'] and r['score']==[0,0]


def test_native_right_coaching():
    from scripts.experimental import tt953_early_proof as A
    p,s = _read(A.PLAN),_read(A.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert s['advance'] and _hash(A.PLAN)==s['protocol']
    assert len(s['files'])==len(s['solved'])==8 and s['stable']==[1,4,10,16,24]
    for name,h in s['files'].items():
        f = A.path(int(name))
        z = _read(f)
        c = p['cases'][int(name)]
        w = A.A.episode(c['job'])['windows'][c['k']]
        n = c['lead']
        assert _hash(f)==h and z['protocol']==s['protocol'] and z['case']==c
        assert z['history'][:2]==w['pre'][-n-1:][:2]
        assert z['t0']==w['t']-n and z['receipt']==z['expected']
        assert z['replay']['legal'] and z['replay']['commands']==A.digest_json(z['tape'])
        assert c['idx'] in s['solved']


def test_cross_launch_early_feedback():
    from scripts.experimental import tt954_early_transfer as A
    p,s = _read(A.PLAN),_read(A.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert _hash(A.PLAN)==s['protocol']
    source = {A.A.episode(c['job'])['card']['id'] for c in p['cases']}
    groups = {}
    for i,(b,h) in enumerate(zip(p['jobs'],s['files'],strict=True)):
        f = A.path(i)
        z = _read(f)
        assert _hash(f)==h and z['protocol']==s['protocol']
        pt = A.A.episode(b['job'])
        assert pt['card']['id'] not in source
        for c,r in zip(b['cases'],z['rows'],strict=True):
            n,x = A.cue(pt['windows'][c['k']])
            assert n==c['lead'] and x.tolist()==c['key'] and r['c']==c
            u,v,_ = A.infer(x,p['lessons'])
            assert [u,v]==r['idx'] and r['near']==r['all'][u] and r['stable']==r['all'][v]
            groups.setdefault(b['job']['tag'],[]).append(r)
    assert s['groups']=={k:A.stats(v) for k,v in groups.items()}
    assert s['stats']==A.stats(sum(groups.values(),[])) and s['stats']['agree']==43
    assert s['groups']['expanded']['recover']==2 and s['groups']['old']['recover']==7
    assert not s['choice'] and not s['advance']


def test_mixed_acquisition():
    from scripts.experimental import tt955_mixed_acquisition as A
    p,s = _read(A.PLAN),_read(A.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert _hash(A.PLAN)==s['protocol']
    assert np.isclose(np.trace(p['cov']),15*.20**2)
    assert min(np.linalg.eigvalsh(p['cov']))>0
    agree = 0
    for i,(b,h) in enumerate(zip(p['jobs'],s['files'],strict=True)):
        f = A.path(i)
        z = _read(f)
        assert _hash(f)==h and z['protocol']==s['protocol']
        assert [r['c'] for r in z['rows']]==b['cases']
        agree += sum(r['observed']==r['c']['paid'] for r in z['rows'])
        r = z['rows'][-1]
        assert not r['observed'] and not r['c']['paid']
        for key in ('cold','prior'):
            a = r[key]
            paid = sum((v['legal'][-24:] for v in a['history']),[])
            assert a['first']==(paid+[True]).index(True)+1
            assert a['score']==sum(a.get('test',[]))
    assert agree==s['agreement']==23 and not s['advance'] and not s['acceleration']
    assert s['stats']['prior']['early']==6 and s['robust']==7


def test_edit_planes():
    from scripts.experimental import tt956_motion_planes as A
    p,s = _read(A.PLAN),_read(A.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert _hash(A.PLAN)==s['protocol']
    for axes in p['axes'].values():
        np.testing.assert_allclose(np.array(axes)@np.transpose(axes),np.eye(2),atol=1e-10)
        d = A.probes(axes)
        assert d.shape==(8,32,5) and not d[:,20:].any()
        np.testing.assert_allclose(d[::2],-d[1::2])
    groups = {}
    for i,(b,h) in enumerate(zip(p['jobs'],s['files'],strict=True)):
        f = A.path(i)
        z = _read(f)
        assert _hash(f)==h and z['protocol']==s['protocol']
        assert [r['c'] for r in z['rows']]==b['cases']
        groups.setdefault(b['job']['tag'],[]).extend(z['rows'])
    assert {k:A.stats(v) for k,v in groups.items()}==s['groups']
    assert A.stats(sum(groups.values(),[]))==s['stats'] and s['stats']['agree']==43
    assert s['reuse'] and s['advance']==['previous']
    assert s['groups']['expanded']['previous']['saves']==5
