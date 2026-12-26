"""CL1622. Describe opportunity, conflicting actions and lost hits on saved branches."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .pair_leverage_play import read
from .pair_leverage import ROOT, MENU, cell, src, ref


def cause(row):
    if row['start'] is None:
        return 'silent'
    for k,(v,z,_,t) in enumerate(row['impacts'][0],2):
        if not t:
            return f'missing{k}'
        if t>=row['deadline']:
            return f'late{k}'
        if v<=.05:
            return f'lift{k}'
        if z<.045:
            return f'rise{k}'
    return 'pair'


def limits(rows):
    """One common choice per subset, preserving each prior hit on the same histories."""
    n = np.array([r['scores'] for r in rows])
    actions = [j for j,m in enumerate(MENU) if m[0] in (-1,0)]
    possible = n[:,actions]
    base = n[:,0:1]
    gain = ((base<2)&(possible>=2)).sum(0)
    cost = (base-possible).clip(min=0).sum(0)
    return dict(n=len(rows),pairs=int((base>=2).sum()),
                bound=int(((base[:,0]<2)&(possible.max(1)>=2)).sum()),
                common=int(gain[cost==0].max()),improving=int((gain>0).sum()),
                min_displaced=int(cost[gain>0].min()) if (gain>0).any() else None,
                gained=gain.tolist(),lost=cost.tolist())


def inspect(rows):
    causes = Counter(cause(r) for r in rows)
    rev = [j for j,x in enumerate(MENU) if x[0]==0]
    groups = defaultdict(list)
    launches = defaultdict(list)
    changes = []
    for r in rows:
        group = r['cells'][0]
        if group is not None:
            groups[cell('full',group)].append(r)
        launches[r['panel'],r['seed']].append(r)
        wins = [i for i in rev if r['scores'][i]>=2]
        if r['scores'][0]<2 and wins:
            changes.append(dict(panel=r['panel'],seed=r['seed'],arm=r['arm'],origin=cause(r),
                                ratio_body=group,actions=wins,third=r['impacts'][0][1]))
    same = []
    for (panel,seed),seq in launches.items():
        a = limits(seq)
        if not a['bound']:
            continue
        winner = [[i for i in rev if r['scores'][i]>=2] for r in seq if r['scores'][0]<2]
        possible = [set(v) for v in winner if v]
        by_body = defaultdict(list)
        for r in seq:
            if r['cells'][0] is not None:
                by_body[cell('full',r['cells'][0])].append(r)
        same.append(dict(panel=panel,seed=seed,bound=a['bound'],common=a['common'],
                         by_body=sum(limits(x)['common'] for x in by_body.values()),
                         intersection=sorted(set.intersection(*possible))))
    return dict(failure=causes,cells={k:limits(x) for k,x in groups.items()},
                changes=changes,launches=same,
                shared={k:sum(y[k] for y in same) for k in ('common','bound','by_body')})


def main():
    logged = read('play.json.gz')
    files = list(map(Path,logged['pins']))
    assert src.pins(files)==logged['pins']
    files += [Path(__file__),ROOT/'play.json.gz']
    out = {}
    for name,file in [('practice','practice.json.gz'),('screen','bounds.json.gz')]:
        rows = read(file)['rows']
        out[name] = inspect(rows)
        print(name,out[name]['failure'],out[name]['shared'])
    with (ROOT/'audit.json').open('x') as f:
        json.dump(dict(stats=out,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
