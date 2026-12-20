"""CL649. Verify complete active games and the origin of each visual update."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import moving_forecast as job, follow_games_score as old
from .moving_forecast import ROOT,ROLES,live,digest
from .follow_games_score import review,compare,_read,_write


def verify(root,role,i,files,body=None):
    from scripts.experimental import tt1188_switch_witness as w
    paths = [root/role/f'live-{i}.json.gz',root/role/f'replay-{i}.json']
    files.update(paths)
    files.add(Path(w.__file__))
    d,proof = map(_read,paths)
    for obj in d,proof:
        assert all(digest(f)==v for f,v in obj['pins'].items())
    games = d['games']
    assert len(games)==live.N and d['role']==role
    for g,proofs in zip(games,proof['proofs'],strict=True):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['returns']==g['points'][-1]['closing_count']==len(g['requests'])-1
        for p,r in zip(g['points'],proofs,strict=True):
            assert w.digest_json(p['events'])==r['events']
            assert w.digest_json(p['placements'])==r['placements']
            assert r['count']['closing']==p['closing_count']
    old.count(games,body or ('frozen' if role=='static' else role))
    return games,d['cpu']+proof['cpu']


def audit(games,k):
    seen,changes = 0,[]
    for i,g in enumerate(games):
        stream = [o[1] for p in g['points'] for o in p['obs']]
        for j,r in enumerate(g['requests']):
            a,t = r['optics'],r['tick']
            assert a['seen']==seen
            n = 0
            for x in stream[:t+1][::-1]:
                if x is None or x[4]>=-.85:
                    break
                n += 1
            assert a['length']==n
            if a['changes']:
                assert n<=4
                changes.append(dict(game=i,request=j,won=j<g['returns'],**a))
                for c in a['changes']:
                    assert c['tick'] in ((4,) if k=='single' else (2,4))
                    assert c['gain']==1. or (seen and k=='learned')
            if 'at' in a:
                assert k=='learned'
                assert job.optics.cam.measurement(stream[t:t+a['at']+1])[0]==a['at']
                seen += 1
    return dict(updates=seen,revisions=changes)


def describe(games):
    s = review.checks.statistics(games)
    for k in ('blocks','first','later'):
        s.pop(k)
    return s


def contrast(games,k,v):
    a,b = games[k],games[v]
    assert all(g['points'][0]['card']==h['points'][0]['card'] for g,h in zip(a,b,strict=True))
    c = compare(a,b)
    med = lambda series: np.median([g['returns'] for g in series])
    c['passed'] = bool(c['passed'] and med(a)>=med(b))
    print(k,v,c['delta'],c['without_best'],c['halves'],c['passed'])
    return c


def sources(root):
    files = {root/'PROTOCOL.md',Path(__file__),live.panel.ALLOCATION}
    files.update(Path(m.__file__) for m in (job,live,old,old.audit,review,review.checks,
                            review.checks.audit,review.checks.earlier,review.checks.audit.audit,
                            review.checks.audit.timing))
    return files


def save(root,files,start,cpu,**kwargs):
    _write(root/'results.json',dict(**kwargs,cpu=cpu+process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def report():
    start = process_time()
    files = sources(ROOT)
    games,summary,details = {},{},{}
    cpu = 0.
    for i,k in enumerate(ROLES):
        games[k],cost = verify(ROOT,k,i,files)
        cpu += cost
        details[k] = audit(games[k],k)
        d = summary[k] = describe(games[k])
        print(k,d['scores'],d['total'],d['median'],len(details[k]['revisions']),details[k]['updates'])
    for k in ('carry','frozen'):
        games[k],_ = verify(live.ROOT,k,live.ROLES.index(k),files)
        summary[k] = describe(games[k])
    contrasts = {k+'_'+v:contrast(games,k,v) for k,v in (('twice','carry'),('single','carry'),
                                ('learned','twice'),('twice','static'),('static','frozen'))}
    save(ROOT,files,start,cpu,summary=summary,details=details,contrasts=contrasts)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
