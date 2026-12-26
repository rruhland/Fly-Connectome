"""CL1136. Verify the frozen exit update and grade placement separately from lift."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import exit_transfer as run, exit_memory_score as prior
from .exit_transfer import ROOT,ROLES,old
from .exit_memory_score import baseline,sim,matched,base,stats


def verify(g):
    start = process_time()
    audit = baseline.audit
    def check(history,index,role):
        with patch.object(baseline,'run',old),patch.object(old.old,'restore',run.pooled):
            return audit(history,index,'shared')
    with patch.multiple(baseline,run=run,ROLES=ROLES,audit=check):
        records,writes,_ = baseline.verify(g)
    rows = sim.play.read(run.path(g))
    history = {k:[r for r in rows if r['role']==k] for k in ROLES}
    zero = history['zero']
    camera = {k:prior.inspect(history[k],k,zero) for k in ('first','online')}
    # Check every zero-control offer at a fresh zero offset.
    camera['zero'] = [prior.inspect([r],'first',[r])[0] for r in zero]
    return records,writes,camera,process_time()-start


def placement(groups,traces):
    scores = {}
    for k,rows in groups.items():
        seconds = [r for r in rows if len(r['active'])>1 and r['active'][1]]
        kept = [r for r in seconds if len(r['contacts'])>=3]
        scores[k] = dict(kept=[r['seed'] for r in kept],
            counts=[sum(r['group']==g for r in kept) for g in range(4)],
            speed={r['seed']:1000*abs(traces[k,r['seed']]['contacts'][1]['outgoing'][1]) for r in seconds})
    pairs = {}
    online = scores['online']
    for k in scores.keys()-{'online'}:
        common = sorted(online['speed'].keys() & scores[k]['speed'].keys())
        diff = [x-y for x,y in zip(online['counts'],scores[k]['counts'],strict=True)]
        pairs[k] = dict(n=len(common),diff=diff,net=sum(diff),omit=sum(diff)-max(diff),
                        **{t:mean(scores[t]['speed'][i] for i in common) for t in (k,'online')})
    return dict(scores=scores,pairs=pairs)


def main():
    start = process_time()
    earlier = run.run.ROOT/'results.json'
    record = json.loads(earlier.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',earlier,*map(Path,record['pins']),
             *[run.path(g) for g in range(4)]}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds = []
    traces,updates,cpu,cameras = {},[],0.,[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,camera,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            updates.append(writes)
            cameras.append(camera)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),phases=baseline.phases(v)) for k,v in groups.items()}
    contrasts = {k:matched.contrast('online',k,groups,traces,waits) for k in ('first','zero')}
    c = contrasts['zero']
    motion = c['motion']
    checks = dict(gain=all(c['changes'][f]['drop_best_group']>0 for f in ('pair','active')),
                  continued=all(contrasts['first']['changes'][f]['net']>0 for f in ('pair','active')),
                  retained=not c['changes']['second']['losses'],starts=not c['new_misses'],
                  settled=set(scores['online']['sustained'])<=set(scores['zero']['sustained']),
                  smooth=all(motion['online'][f]<=1.1*motion['zero'][f] for f in ('jerk','fast')))
    positions = placement(groups,traces)
    z = positions['pairs']['zero']
    checks.update(position=z['omit']>0 and z['online']<z['zero'],
                  updating=positions['pairs']['first']['net']>0)
    d = dict(placement=positions,statistics=scores,updates=updates,cameras=cameras,contrasts=contrasts,
             checks=checks,passed=all(checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
