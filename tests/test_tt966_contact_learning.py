from pathlib import Path
from scripts.experimental import tt960_practice_audit as A,tt966_pitch_transfer as T
from scripts.experimental import tt967_preparation as P,tt968_offset_credit as U
from scripts.experimental.tt4_transfer_trial import _read,_hash


def verify(m):
    p = _read(m.PLAN)
    s = _read(m.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert s['protocol']==_hash(m.PLAN)
    return p,s


def test_prior_mixed_reissue():
    s = _read(A.ROOT/'summary.json')
    assert s['runner']==_hash(A.RUNNER) and s['auditor']==_hash(Path(A.__file__))
    assert s['paired']==A.compare() and len(s['paired'])==9
    assert s['early']==A.results(A.F,'early')
    assert s['edit']==A.results(A.E,'edit')
    assert s['early']['samples']+s['edit']['samples']==200015
    assert min(s[k]['nearest'] for k in ('early','edit'))>.012


def test_pitch_forecast():
    p,s = verify(T)
    rows = []
    for b,h in zip(p['jobs'],s['files'],strict=True):
        f = T.path(b['i'])
        assert h==_hash(f)
        z = _read(f)
        assert z['protocol']==s['protocol']
        for r in z['rows']:
            assert r['group']==2*(r['z'][3]>0)+(r['z'][-2]>r['z'][-3])
            assert r['legal'][0]==r['paid']
            rows.append(r)
    assert T.score(rows)==s['s'] and s['n']==s['agree']==len(rows)==109
    assert s['s']['scores']==[89,91,89,86,87,86] and not s['advance']


def test_sampled_support():
    p,s = verify(P)
    assert not s['advance'] and len(s['groups'][0])==10
    for i,(b,h) in enumerate(zip(p['jobs'],s['files'],strict=True)):
        f = P.path(i)
        z = _read(f)
        assert h==_hash(f) and b==z['case'] and z['protocol']==s['protocol']
        r = min(max(r['ticks'])/r['time'] for r in z['records'])
        assert r==z['records'][0]['ratio'] and r<1
        assert r in s['groups'][int(b['paid'])]


def test_contact_offset_practice():
    _,s = verify(U)
    groups = [_read(T.path(i))['rows'] for i in range(24)]
    assert s['policy']==U.fit(sum(groups,[])) and s['advance']
    for mode in ('fit','online','held'):
        assert U.evaluate(groups,mode)==s['stats'][mode]
    assert [s['stats'][mode]['net'] for mode in ('fit','online','held')]==[8,4,6]
    assert not sum(v['lost'] for v in s['stats'].values())
    for i,g in enumerate(groups):
        rule = U.fit(sum(groups[:i],[]))
        assert [U.act(rule,v['z'][3]) for v in g]==[r[3] for r in s['stats']['online']['rows'] if r[0]==i]
