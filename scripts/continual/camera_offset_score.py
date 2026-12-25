"""CL1009. Independently reconstruct all camera bias updates from public records."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

import numpy as np

from . import camera_offset as run, camera_carry_score as base, probe_again_score as cost
from .camera_offset import ROOT,ROLES,start
from .camera_carry_score import sim,replay,load,prior,SCHEDULE


def signal(r):
    if len(r['x']['slopes'])<3:
        return None
    encoders = np.array([t['encoder'] for t in r['idle'][-5:]])
    np.testing.assert_array_equal(encoders,r['x']['idle'])
    return float(np.median(r['x']['slopes'])-np.median(encoders[:,1:4].sum(1)))


def forecast(history,r,model):
    raw = signal(r)
    if raw is None or not history:
        fallback = base.forecast(history,dict(r,role='anchor'),model)['estimate']
        return dict(estimate=fallback,raw=raw,method='anchor')
    samples = []
    for row in history+[r]:
        visual = signal(row)
        if visual is None:
            continue
        if not samples:
            anchor = base.forecast(history,dict(row,role='anchor'),model)['estimate']
            samples.append(anchor-visual)
        if row is r or r['role']=='locked':
            break
        value = row['lesson']['adjusted']
        if value is not None:
            samples.append(value-sum(row['prefix']['prep'][-1]['issued'])-visual)
    return dict(estimate=raw+sum(samples)/len(samples),raw=raw,method='bias')


def verify(g):
    begin = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,forecast)
    cold = sim.play.read(base.run.path(g))[0]
    for (k,m,h),r in zip(records,sim.play.read(ROOT/f'part-{g}.json.gz'),strict=True):
        assert (k,m['seed'])==(r['role'],r['seed'])
        if not r['offer']:
            assert all(r[f]==cold[f] for f in ('warm','idle','estimate','prefix','trace','contacts','detections'))
        m['visible'] = r['cue']['raw'] is not None
        if h is not None:
            m['event'] = base.event(SCHEDULE[g],m['offer'])
            m['category'] = prior.category(SCHEDULE[g],m['offer'])
    return records,process_time()-begin


def grade(groups,waits,holds,budget):
    roles = (*ROLES,'nearest','probe')
    result = base.contrast(groups,waits,holds,roles)
    result.update(events={k:base.by_event(v) for k,v in groups.items()},budget=budget)
    return result


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(base.__file__),Path(cost.__file__),
             *[ROOT/f'part-{g}.json.gz' for g in range(4)]}
    old = load(cost.ROOT/'results.json',files)
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds = [h for h in old['holds'] if h['role'] in ('nearest','probe')]
    for k in ('nearest','probe'):
        groups[k],waits[k] = old['groups'][k],old['waits'][k]
    cpu,traces = 0.,{}
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
            for p in (base.run.path(g),ROOT/f'part-{g}.json.gz',cost.ROOT/f'part-{g}.json.gz'):
                files.add(p)
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in groups})
    base.match(groups,traces,tuple(groups))
    result = grade(groups,waits,holds,cost.budget(groups,traces))
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['checks'],result['budget'],result['cpu'])
    for name,v in result['parts'].items():
        print(name,[(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses'],round(r['tilt'],2))
                    for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
