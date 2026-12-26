"""CL1157. Independently reconstruct the feasible interval and each release lesson."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import pose_budget as run,pose_room_score as old,roll_grip_score as grip,clear_desk_score as prior
from .pose_budget import ROOT,ROLES
from .pose_room_score import STEP,sim,audit,base,stats,continuous


def reference(estimate,shift,previous,wide):
    cap = 18 if wide else 11
    feasible = [i for i in range(-cap,cap+1) if all(abs(i*STEP-v)<=45*STEP for v in previous[1:4])]
    assert set(range(-11,12)).issubset(feasible)
    value = min(feasible,key=lambda i:(abs(estimate+shift+3*i*STEP),-i))
    return [0.,value*STEP,value*STEP,value*STEP,0.]


def check_return(r,parent):
    def pose(a,b,p):
        return reference(a,b,p,r['role']!='narrow')
    with patch.object(old,'reference',pose):
        return old.check_return(r,parent)


def verify(g):
    start = process_time()
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=check_return)
    with (patch.multiple(prior,run=run,ROLES=ROLES),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    base_row = next(r for r in sim.play.read(run.prior.path(g)) if r['role']=='blade')
    slope = json.loads(run.play.PRIOR.read_text())['slope']
    by_role = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        other = base_row if k=='narrow' else next(r for r in rows if r['role']=='wide')
        assert all(history[0][f]==other[f] for f in ('prefix','trace','detections'))
        labels = []
        by_role[k] = []
        for r in history:
            grip.reference.check_view(r,'blade',[])
            shift = mean(labels)/slope if labels and k!='wide' else 0.
            assert abs(shift-r['release_shift'])<1e-10
            by_role[k].append(dict(seed=r['seed'],incoming=r['lesson']['incoming'],shift=shift,n=len(labels)))
            if r['lesson']['incoming'] is not None:
                labels.append(r['lesson']['incoming'])
    return records,writes,signals,by_role,process_time()-start


def main():
    start = process_time()
    source = run.old.ROOT/'results.json'
    reference_data = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,*map(Path,reference_data['pins']),
             Path(run.__file__).with_suffix('.cjs'),*[run.path(g) for g in range(4)]}
    refs = ('blade','mount','release')
    groups,waits,signals = [dict({k:[] for k in ROLES},**{k:reference_data[t][k] for k in refs})
                            for t in ('groups','waits','signals')]
    holds = reference_data['holds'][:]
    traces,updates,shifts,cpu = {},[],[],0.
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
            for data in (run,run.prior,run.old):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(data.path(g)) if r['role'] in groups})
            updates.append(writes)
            shifts.append(lessons)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),details=old.details(traces,groups,k)) for k,v in groups.items()}
    contrasts = {k:{b:audit.compare(k,b,groups,traces,waits,scores) for b in groups if k!=b} for k in ROLES}
    d = dict(statistics=scores,updates=updates,signals=signals,shifts=shifts,contrasts=contrasts,
             passed={k:all(contrasts[k]['blade']['checks'].values()) for k in ROLES})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
