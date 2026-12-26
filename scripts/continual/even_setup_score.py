"""CL1123. Reissue both setup profiles' common endpoints and the changed histories."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import centered_setup_score as paired, even_setup as run
from .even_setup import ROOT, ROLES, previous, desk
from .centered_setup_score import matched,base,sim,stats


def verify(g):
    with patch.object(paired,'run',run):
        return paired.verify((g,True))


def main():
    start = process_time()
    old = previous.ROOT/'results.json'
    data = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),
             *[run.path(g) for g in range(4)],*map(Path,data['pins'])}
    groups,waits,holds = (data[k] for k in ('groups','waits','holds'))
    starts,updates,traces,cpu = data['starts'],data['updates'],{},0.
    starts['even'],updates['even'] = [],[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,header,labels,elapsed) in enumerate(pool.map(verify,range(4))):
            starts['even'].append(header)
            updates['even'].append(writes)
            cpu += elapsed
            for k,r,h in records:
                role = 'even_'+k
                r['role'] = role
                if h is None:
                    assert not r['allowed'] and not r['wrote']
                    waits.setdefault(role,[]).append(r)
                else:
                    assert r['write'] is None or r['write']>=0
                    groups.setdefault(role,[]).append(dict(r,receipt=labels[k,r['seed']]))
                    holds.append(dict(h,role=role))
            for tag,module in [('even',run),('center',previous),('old',desk)]:
                for r in sim.play.read(module.path(g)):
                    traces[tag+'_'+r['role'],r['seed']] = r
    scores = {k:stats(v,waits[k]) for k,v in groups.items()}
    comparisons = [(f'even_{role}',f'{tag}_{role}') for role in ROLES for tag in ('old','center')]
    comparisons.append(('even_carry','even_static'))
    contrasts = {a+'_'+b:matched.contrast(a,b,groups,traces,waits) for a,b in comparisons}
    warm = {k:base.paired.totals([r['motion']['measured'] for r in v]) for k,v in starts.items()}
    a,b = 'even_carry','old_carry'
    comparison = contrasts[a+'_'+b]
    v,w = scores[a],scores[b]
    tests = dict(quieter=len(v['flags'])<len(w['flags']) and not comparison['flags'],
                 sustained=not set(v['sustained']).difference(w['sustained']),
                 starts=not comparison['new_misses'],
                 opening=109610 in comparison['changes']['second']['gains'],
                 retention=not any(comparison['changes'][m]['losses'] for m in ('second','pair')),
                 startup=all(warm['even'][k]<=1.1*warm['old'][k] for k in ('jerk','fast')),
                 motion=all(comparison['motion'][a][k]<=1.1*comparison['motion'][b][k] for k in ('jerk','fast')))
    d = dict(starts=starts,updates=updates,statistics=scores,contrasts=contrasts,startup=warm,
             checks=tests,passed=all(tests.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['cpu'],tests)
    for k,v in scores.items():
        print(k,v['flags'],v['sustained'],v['all'])


if __name__=='__main__':
    main()
