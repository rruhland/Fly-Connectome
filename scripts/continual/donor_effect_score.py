"""CL1100. Grade within each history and compare subsequent arrivals."""
from pathlib import Path
from statistics import median
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import history_effect_score as score,donor_effect as run
from .donor_effect import ROLES,ROOT,cuts


def replies(a,b):
    pairs = score.compare(a,b)
    shifts = []
    for r in pairs:
        # Only the next actual offer in the same point. Exclude a re-serve.
        x,y = ([v for v in rows if v['game']==r['i']] for rows in (a,b))
        if r['matched'] and x[1]['point']==x[0]['point'] and y[1]['point']==y[0]['point']:
            assert x[1]['leg']==y[1]['leg']==1
            shifts.append(r['matched'][0])
    return dict(pairs=pairs,n=len(shifts),
                mm=median(e['shift']*1000 for e in shifts) if shifts else None,
                ms=median(abs(e['ms']) for e in shifts) if shifts else None)


def openers(slot):
    games = score.worker._read(cuts.paths(slot)[0])['games']
    return [next(p for p in g['points'] if p['offers'])['placements']['delivered'] for g in games]


def compare_targets(ref,other):
    rows = []
    for i,(a,b) in enumerate(zip(ref,other,strict=True)):
        assert a[0]['near_bounce']==b[0]['near_bounce']
        if min(len(a),len(b))<2:
            continue
        x,y = a[1],b[1]
        assert x['leg']==y['leg']==1
        if x['target']!=y['target'] or not (x['near_bounce'] and y['near_bounce']):
            continue
        def interval(z):
            return z[1]['near_bounce']['time']-z[0]['near_contact']['time']
        dist = np.linalg.norm(np.subtract(x['near_bounce']['location'][:2],y['near_bounce']['location'][:2]))
        rows.append(dict(game=i,mm=1000.*dist,ms=1000.*abs(interval(a)-interval(b))))
    return dict(rows=rows,mm=median(r['mm'] for r in rows) if rows else None,
                ms=median(r['ms'] for r in rows) if rows else None)


def main():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',run.run.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (score,score.motion,run.branch,cuts,run,run.states))
    with cuts.context(),patch.multiple(score,ROOT=ROOT,ROLES=ROLES):
        groups,cpu = zip(*(score.verify(i,files) for i in range(4)))
        metrics = [score.grade(v,i) for i,v in enumerate(groups)]
    pairs = {k:replies(groups[0],groups[j]) for j,k in enumerate(ROLES[1:4],1)}
    ref = openers(0)
    for j,k in enumerate(ROLES[1:4],1):
        pairs[k]['same_target'] = compare_targets(ref,openers(j))
    table = score.worker._read(run.run.ROOT/'results.json')['summaries']
    for i,k in enumerate(ROLES[:4]):
        x = metrics[i]
        assert x['all'][k]['legal']==table[k]['total']
        assert x['opening'][k]['legal']==sum(table[k]['first_legal'])
        print(k,[(a,v['legal'],len(v['gains']),len(v['losses']),round(v['gap'],3))
                 for a,v in x['all'].items()])
    result = dict(groups=groups,metrics=metrics,pairs=pairs,cpu=sum(cpu)+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):score.digest(f) for f in files})
    score.worker._write(ROOT/'results.json',result)
    print(result['cpu'])


if __name__=='__main__':
    main()
