"""CL1472. Reconstruct delayed optical learning, count streaks and verify native proof."""
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np
from . import table_queue as study, intercept_games_score as earlier
from .intercept_games_score import _read,digest,review


def views(games,ages):
    """Reconstruct the delivered sequence independently at each new serve."""
    output = []
    for g,age in zip(games,ages,strict=True):
        points = []
        for p in g['points']:
            inputs = p['obs']
            obs = [[r,inputs[j-age][1] if j>=age else None,q,ref]
                   for j,(r,_,q,ref) in enumerate(inputs)]
            points.append(dict(p,obs=obs))
        output.append(dict(g,points=points))
    return output


def read(root,role,i,files,n):
    from scripts.experimental import tt1188_switch_witness as witness
    paths = [root/role/f'live-{i}.json.gz',root/role/f'replay-{i}.json']
    files.update(paths)
    files.add(Path(witness.__file__))
    data,proof = map(_read,paths)
    for d in (data,proof):
        assert all(digest(k)==v for k,v in d['pins'].items())
        files.update(map(Path,d['pins']))
    assert data['role']==role and len(data['games'])==n
    for g,record in zip(data['games'],proof['proofs'],strict=True):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['points'][-1]['closing_count']==g['returns']
        assert len(g['requests'])==g['returns']+1
        previous = 0
        for p,check in zip(g['points'],record,strict=True):
            assert p['opening_count']==previous
            assert witness.digest_json(p['events'])==check['events']
            assert witness.digest_json(p['placements'])==check['placements']
            assert p['closing_count']==check['count']['closing']
            previous = p['closing_count']
    return data['games'],data['cpu']+proof['cpu']


def notes(games,ages):
    offers = review.feedback(views(games,ages),'carry')
    s = review.checks.statistics(games)
    s.pop('blocks')
    s['optical'] = offers
    s['strokes'] = len([r for g in games for r in g['requests']])
    s['motion'] = earlier.motion(games) if s['later'][0] else None
    s['contacts'] = s['first'][1]+s['later'][1]
    s['third'] = sum(n>=3 for n in s['scores'])
    s['ids'] = [g['points'][0]['card']['id'] for g in games]
    assert s['later'][0]==s['total']-s['opponent_misses']
    return s


def compare(s,r):
    assert s['ids']==r['ids']
    a,b = np.array(s['scores']),np.array(r['scores'])
    ids = np.array(s['ids'])
    delta = a-b
    return dict(net=int(delta.sum()),without_best=int(delta.sum()-delta.max(initial=0)),
        improved=ids[delta>0].tolist(),regressed=ids[delta<0].tolist(),
        gained=int(delta.clip(min=0).sum()),lost=int((-delta).clip(min=0).sum()),
        saved=ids[(a>0)&(b==0)].tolist(),failed=ids[(b>0)&(a==0)].tolist())


def sources():
    return {Path(m.__file__) for m in (study,earlier,review,review.checks,review.checks.audit,
            review.checks.audit.audit,review.checks.audit.timing,earlier.wrist,earlier.wrist.old)}|{Path(__file__)}


def save(root,files,cpu,**kwargs):
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in sorted(files)}
    result = dict(cpu=cpu,pins=pins,**kwargs)
    (root/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print('CPU',cpu,flush=True)


def main():
    start = process_time()
    files = sources()
    stats,rows,cpu = {},{},0.
    for i,(role,(lag,_)) in enumerate(study.DELAYS.items()):
        g,cost = read(study.ROOT,role,i,files,study.N)
        rows[role] = g
        cpu += cost
        s = stats[role] = notes(g,[lag]*len(g))
        assert s['ids']==[r['id'] for r in _read(study.prior.DECK)['deck']['assessment'][:len(g)]]
        print(role,s['total'],s['scores'],s['contacts'],s['histories'],flush=True)
    same = {}
    for k in ('actions','events','placements','obs'):
        same[k] = [all(p[k]==q[k] for p,q in zip(a['points'],b['points'],strict=True))
                   if len(a['points'])==len(b['points']) else False
                   for a,b in zip(rows['camera'],rows['actuation'],strict=True)]
    diffs = {r:compare(s,stats['native']) for r,s in stats.items() if r!='native'}
    save(study.ROOT,files,cpu+process_time()-start,stats=stats,single_match=same,comparisons=diffs)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main()
