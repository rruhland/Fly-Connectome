"""CL1159. Verify all movements and optical lessons on changed release histories."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import drop_switch as run,pose_budget_score as earlier,hold_reality
from .drop_switch import ROOT,ROLES
from .pose_budget_score import old,grip,prior,sim,audit,base,stats,continuous


def departures(r):
    before = [t for t in r['trace'] if t['obs']['now']<=1e-8]
    assert len(before)==16 and all(t['issued']==r['prefix']['origin'] for t in before)
    return [hold_reality.excursion([t['measured'][1:4] for t in before],i) for i in range(13)]


def verify(g):
    start = process_time()
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=earlier.check_return)
    with (patch.multiple(prior,run=run,ROLES=ROLES),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    slope = json.loads(run.play.PRIOR.read_text())['slope']
    cold = next(r for r in rows if r['role']=='wide')
    by_role = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert bool(sum(writes[k][1:]))==(k!='startup')
        if k=='both':
            assert all(history[0][f]==cold[f] for f in ('prefix','trace','detections'))
        if k=='startup':
            assert history[0]['prefix']==cold['prefix']
        labels = []
        by_role[k] = []
        for r in history:
            grip.reference.check_view(r,'blade',[])
            shift = mean(labels)/slope if labels and k in ('both','startup') else 0.
            assert abs(shift-r['release_shift'])<1e-10
            by_role[k].append(dict(seed=r['seed'],incoming=r['lesson']['incoming'],shift=shift,
                                   n=len(labels),departures=departures(r)))
            if r['lesson']['incoming'] is not None:
                labels.append(r['lesson']['incoming'])
    return records,writes,signals,by_role,process_time()-start


def phases(rows,traces):
    def subset(ids):
        v = [r for r in rows if r['offer'] in ids]
        tape = [traces[r['role'],r['seed']] for r in v]
        drift = [abs(t['contacts'][0]['outgoing'][1])*1000 for t in tape if t['contacts']]
        return dict(n=len(v),starts=sum(r['gate'] is not None for r in v),
                    second=sum(int(len(r['active'])>1 and r['active'][1]) for r in v),
                    pair=sum(int(len(r['active'])>2 and all(r['active'][1:3])) for r in v),
                    hits=sum(sum(r['active']) for r in v),contacts=len(drift),drift=mean(drift) if drift else None)
    return {name:subset(ids) for name,ids in dict(first=[0],repeat=[1,2],switch=[3],
            changed=[4,5],restore=[6],again=[7],switches=[3,6],after=[4,5,7]).items()}


def main():
    start = process_time()
    source = run.previous.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(hold_reality.__file__),
             Path(hold_reality.forecast.__file__),*map(Path,json.loads(source.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    groups,waits,signals = [{k:[] for k in ROLES} for _ in range(3)]
    holds,traces,updates,shifts,cpu = [],{},[],[],0.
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
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            updates.append(writes)
            shifts.append(lessons)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),details=old.details(traces,groups,k),phases=phases(v,traces))
              for k,v in groups.items()}
    contrasts = {k:{b:audit.compare(k,b,groups,traces,waits,scores) for b in groups if k!=b} for k in ROLES}
    d = dict(statistics=scores,updates=updates,signals=signals,shifts=shifts,contrasts=contrasts,
             passed={k:all(c['checks'].values()) for k,c in contrasts['both'].items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
