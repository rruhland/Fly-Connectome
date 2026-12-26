"""CL1146. Reconstruct the memory state and scores around a camera shift."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import camera_bump as run,clear_desk_score as prior
from .camera_bump import ROOT,ROLES,fit
from .clear_desk_score import baseline,sim,matched,base,stats,pilot


def verify(g):
    start = process_time()
    with patch.multiple(prior,run=run,ROLES=ROLES):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    histories = {k:[r for r in rows if r['role']==k] for k in ROLES}
    for k,v in histories.items():
        angle = n = 0
        for j,r in enumerate(v):
            assert r['roll_before']==angle and r['previous_falls']==n
            if not j or j==1 and k=='latest':
                ref = histories['once'][j]
                assert r['trace']==ref['trace'] and r['detections']==ref['detections']
            cue = fit.slope(r['detections'])
            assert cue==r['fall']
            if cue and (k=='latest' or k=='once' and n==0):
                angle = max(-15.,min(15.,angle+cue['angle']))
                n += 1
    memory = {k:[{a:r[a] for a in ('offer','seed','roll_before','fall','previous_falls')}
                  for r in v] for k,v in histories.items()}
    return records,writes,signals,memory,process_time()-start


def phases(rows):
    def count(ids):
        v = [r for r in rows if r['offer'] in ids]
        return dict(n=len(v),starts=sum(r['gate'] is not None for r in v),
                    second=sum(int(len(r['active'])>1 and r['active'][1]) for r in v),
                    pair=sum(int(len(r['active'])>2 and all(r['active'][1:3])) for r in v),
                    hits=sum(sum(r['active']) for r in v))
    return {k:count(ids) for k,ids in dict(initial=[0],before=[1],moved=[2],later=[3,4,5],
                                          restored=[6],final=[7]).items()}


def main():
    start = process_time()
    earlier = run.run.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(prior.__file__),ROOT/'PROTOCOL.md',
             earlier,*map(Path,json.loads(earlier.read_text())['pins']),*[run.path(g) for g in range(4)]}
    groups,waits,signals = ({k:[] for k in ROLES} for _ in range(3))
    holds,traces,updates,angles,cpu = [],{},[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,visual,memory,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for k in ROLES:
                signals[k].extend(visual[k])
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            updates.append(writes)
            angles.append(memory)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),periods=phases(v)) for k,v in groups.items()}
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    contrasts,checks = {},{}
    for k in ('none','once'):
        c = contrasts[k] = matched.contrast('latest',k,groups,traces,waits)
        a = c['changes']
        m = c['motion']
        checks[k] = dict(gain=all(a[f]['drop_best_group']>0 for f in ('second','active')),
                         retained=all(not a[f]['losses'] for f in ('second','pair')),
                         ready=set(scores['latest']['sustained'])<=set(scores[k]['sustained']),
                         smooth=all(m['latest'][f]<=1.1*m[k][f] for f in ('jerk','fast')))
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,angles=angles,checks=checks,passed=all(all(v.values()) for v in checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
