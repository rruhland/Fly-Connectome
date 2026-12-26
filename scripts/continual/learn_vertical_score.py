"""CL1145. Reconstruct the per-offer roll and compare all activations."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import learn_vertical as run,clear_desk_score as prior
from .learn_vertical import ROOT,ROLES,source,fit
from .clear_desk_score import baseline,sim,matched,base,stats,pilot


def history(rows,k,reference):
    roll = 0.
    count = 0
    lessons = []
    for j,(r,ref) in enumerate(zip(rows,reference,strict=True)):
        assert all(r[x]==ref[x] for x in ('seed','warm','offer','level','angle','mode','sign'))
        if not j:
            assert r['trace']==ref['trace'] and r['detections']==ref['detections']
        assert r['roll_before']==roll and r['previous_falls']==count
        cue = fit.slope(r['detections'])
        assert cue==r['fall']
        started = any(t['started'] for t in r['trace'])
        lessons.append(dict(seed=r['seed'],before=roll,cue=cue,started=started))
        if cue and (k=='update' or not count):
            count += 1
            roll = float(np.clip(roll+cue['angle']/count,-15,15))
    return lessons


def verify(g):
    t = process_time()
    with patch.multiple(prior,run=run,ROLES=ROLES):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    reference = [r for r in sim.play.read(source.path(g)) if r['role']=='carry']
    lessons = {k:history([r for r in rows if r['role']==k],k,reference) for k in ROLES}
    return records,writes,signals,lessons,process_time()-t


def main():
    start = process_time()
    previous = source.ROOT/'results.json'
    earlier = json.loads(previous.read_text())
    files = {Path(__file__),Path(run.__file__),Path(fit.__file__),Path(prior.__file__),
             ROOT/'PROTOCOL.md',previous,*map(Path,earlier['pins']),*[run.path(g) for g in range(4)]}
    groups,waits,signals = ({k:[] for k in ROLES} for _ in range(3))
    for d,name in zip((groups,waits,signals),('groups','waits','signals')):
        d['carry'] = earlier[name]['carry']
    holds = [h for h in earlier['holds'] if h['role']=='carry']
    traces,updates,angles,cpu = {},[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,visual,lessons,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for k in ROLES:
                signals[k].extend(visual[k])
            for data in (source,run):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(data.path(g)) if r['role'] in groups})
            updates.append(writes)
            angles.append(lessons)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),phases=baseline.phases(v)) for k,v in groups.items()}
    contrasts = {k:matched.contrast('update',k,groups,traces,waits) for k in ('carry','once')}
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    for k,c in contrasts.items():
        c['new_starts'] = [r['seed'] for r,s in zip(groups['update'],groups[k],strict=True)
                           if r['gate'] is not None and s['gate'] is None]
    c = contrasts['carry']
    motion = c['motion']
    change = c['changes']
    counts = [sum((r['gate'] is not None)-(s['gate'] is not None)
                  for r,s in zip(groups['update'],groups['carry'],strict=True) if r['group']==g) for g in range(4)]
    checks = dict(starts=sum(counts)>max(counts),
                  second=change['second']['drop_best_group']>0,
                  active=change['active']['drop_best_group']>0,pair=change['pair']['drop_best_group']>=0,
                  learning=all(contrasts['once']['changes'][f]['net']>0 for f in ('second','active')),
                  retained=not change['second']['losses'],
                  ready=set(scores['update']['sustained'])<=set(scores['carry']['sustained']),
                  smooth=all(motion['update'][f]<=1.1*motion['carry'][f] for f in ('fast','jerk')))
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,angles=angles,counts=counts,checks=checks,passed=all(checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
