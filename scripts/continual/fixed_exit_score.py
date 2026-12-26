"""CL1139. Check stationary image estimates and reconstruct all updates."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import fixed_exit as run, exit_memory_score as prior
from .fixed_exit import ROOT,ROLES,old
import numpy as np
from .exit_memory_score import baseline,sim,matched,base,stats


def rebuild(sample):
    # Reconstruct a camera with a constant origin at pixel (0,0).
    ds = sample['detections']
    _,marks = prior.run.camera.marks(sample)
    receipt = prior.run.measure(marks)
    if not receipt:
        return None
    visible = [m for m in marks if m.dx is not None and m.read>=0]
    i = next(i for i,d in enumerate(ds) if d['gate']['verified'])
    stationary = [dict(d,face=[0,0]) if d['face'] else d for d in ds]
    _,absolute = prior.run.camera.marks(dict(seed=0,detections=stationary))
    points = [m for m in absolute if m.dx is not None and m.read>=0]
    assert len(absolute)==len(ds)-i and len(points)==len(visible)
    lows = [j for j in range(1,len(visible)-1)
            if visible[j].gap<min(3.8,visible[j-1].gap,visible[j+1].gap)
            and max(visible[j].frame-visible[j-1].frame,visible[j+1].frame-visible[j].frame)<=85]
    start,end = lows[:2]
    arc = np.array([(m.frame,m.gap,m.dx) for m in points[start:end+1]])
    assert arc[-1,0]==receipt['low']
    delta = arc-arc[0]
    centered = delta[:,1:]-np.outer(delta[:,0]/delta[-1,0],delta[-1,1:])
    slope = np.linalg.lstsq(centered[:,:1],centered[:,1],rcond=None)[0][0]
    a,b = points[end],next(m for m in points if m.frame>=receipt['low']+85)
    return dict(speed=float(20*(b.dx-a.dx-slope*(b.gap-a.gap))/(b.frame-a.frame)))


def verify(g):
    start = process_time()
    audit = baseline.audit
    def check(history,index,role):
        with patch.object(baseline,'run',old.old),patch.object(old.old.old,'restore',old.pooled):
            return audit(history,index,'shared')
    with patch.multiple(baseline,run=run,ROLES=ROLES,audit=check):
        records,writes,_ = baseline.verify(g)
    rows = sim.play.read(run.path(g))
    history = {k:[r for r in rows if r['role']==k] for k in ROLES}
    zero = [r for r in sim.play.read(old.path(g)) if r['role']=='zero']
    camera = {}
    for k in ROLES:
        receipts = [rebuild(r) for r in history[k]]
        with patch.object(prior.run,'measure',side_effect=receipts):
            camera[k] = prior.inspect(history[k],'online' if k=='fixed' else 'first',zero)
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
    online = scores['fixed']
    for k in scores.keys()-{'fixed'}:
        common = sorted(online['speed'].keys() & scores[k]['speed'].keys())
        diff = [x-y for x,y in zip(online['counts'],scores[k]['counts'],strict=True)]
        pairs[k] = dict(n=len(common),diff=diff,net=sum(diff),omit=sum(diff)-max(diff),
                        **{t:mean(scores[t]['speed'][i] for i in common) for t in (k,'fixed')})
    return dict(scores=scores,pairs=pairs)


def main():
    start = process_time()
    earlier = old.ROOT/'results.json'
    record = json.loads(earlier.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',earlier,*map(Path,record['pins']),
             *[run.path(g) for g in range(4)]}
    frame = run.camera.ROOT/'results.json'
    files.update([frame,*map(Path,json.loads(frame.read_text())['pins'])])
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    for k in ('online','zero'):
        groups[k],waits[k] = record['groups'][k],record['waits'][k]
    holds = [h for h in record['holds'] if h['role'] in groups]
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
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(old.path(g)) if r['role'] in groups})
            updates.append(writes)
            cameras.append(camera)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),phases=baseline.phases(v)) for k,v in groups.items()}
    contrasts = {k:matched.contrast('fixed',k,groups,traces,waits) for k in ('single','zero','online')}
    c = contrasts['zero']
    motion = c['motion']
    checks = dict(gain=all(c['changes'][f]['drop_best_group']>0 for f in ('pair','active')),
                  continued=all(contrasts['single']['changes'][f]['net']>0 for f in ('pair','active')),
                  retained=not c['changes']['second']['losses'],starts=not c['new_misses'],
                  settled=set(scores['fixed']['sustained'])<=set(scores['zero']['sustained']),
                  smooth=all(motion['fixed'][f]<=1.1*motion['zero'][f] for f in ('jerk','fast')))
    checks.update(relative=all(contrasts['online']['changes'][f]['net']>0 for f in ('pair','active')))
    positions = placement(groups,traces)
    z = positions['pairs']['zero']
    checks.update(position=z['omit']>0 and z['fixed']<z['zero'],
                  updating=positions['pairs']['single']['net']>0)
    d = dict(placement=positions,statistics=scores,updates=updates,cameras=cameras,contrasts=contrasts,
             checks=checks,passed=all(checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
