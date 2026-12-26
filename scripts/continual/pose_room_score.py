"""CL1155. Replay the active motor and reconstruct the new preparation from public data."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
import numpy as np

from . import pose_room as run,roll_grip_score as grip,clear_desk_score as prior,span_play_score as audit
from .pose_room import ROOT,ROLES
from .clear_desk_score import sim,matched,base,stats,pilot,continuous
from .continuous_ready_score import STEP,paired


def reference(estimate,shift,previous):
    counts = np.rint(np.array(previous[1:4])/STEP).astype(int)
    feasible = [i for i in range(-18,19) if np.max(abs(counts-i))<=30]
    def best_value(options):
        return min(options,key=lambda i:(abs(estimate+shift+3*i*STEP),-i))
    if not feasible:
        targets = [best_value([i for i in range(-18,19) if abs(c-i)<=30]) for c in counts]
        return [0.,*[a*STEP for a in targets],0.]
    best = best_value(feasible)
    return [0.,best*STEP,best*STEP,best*STEP,0.]


def check_return(r,parent):
    previous = np.array(parent['trace'][-1]['issued'])
    origin = reference(r['estimate'],r['release_shift'],previous)
    prep = r['prefix']['prep']
    assert origin==r['prefix']['origin'] and len(prep)==30
    for t in prep:
        q = np.array(t['encoder'])
        np.testing.assert_allclose(q,np.rint(np.array(t['measured'])/STEP)*STEP,atol=1e-10,rtol=0)
        remaining = origin-previous
        extent = max(abs(remaining))
        if extent:
            lead = np.sign(remaining)*(previous-q)>=6*STEP
            rate = np.where(lead | (extent<=4*STEP),1.,2.)
            previous += STEP*np.floor(remaining*rate/extent+.5)
        assert previous.tolist()==t['issued']
    assert previous.tolist()==origin
    u = np.array([t['issued'] for t in [parent['trace'][-1],*prep,*r['trace']]])
    changes = abs(np.diff(u,axis=0))
    assert abs(u).max()<=3 and changes.max()<=8*STEP and changes[:30].max()<=2*STEP
    assert not changes[30].any()
    block = [*prep,r['trace'][0]]
    return dict(measured=paired.measure(block,'measured'),issued=paired.measure(block,'issued'),
                arrival=max(abs(x-y) for x,y in zip(block[-1]['measured'],origin)))


def verify(g):
    start = process_time()
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=check_return)
    with (patch.multiple(prior,run=run,ROLES=ROLES),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    slope = json.loads(run.play.PRIOR.read_text())['slope']
    by_role = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert history[0]['trace']==rows[0]['trace']
        labels = []
        by_role[k] = []
        for r in history:
            grip.reference.check_view(r,'blade',[])
            shift = sum(labels)/len(labels)/slope if labels and k=='release' else 0.
            assert abs(shift-r['release_shift'])<1e-10
            by_role[k].append(dict(seed=r['seed'],incoming=r['lesson']['incoming'],shift=shift,n=len(labels)))
            if r['lesson']['incoming'] is not None:
                labels.append(r['lesson']['incoming'])
    return records,writes,signals,by_role,process_time()-start


def details(traces,groups,k):
    def subset(rows):
        tape = [traces[k,r['seed']] for r in rows]
        hits = [r['contacts'][0] for r in tape if r['contacts']]
        return dict(n=len(rows),contacts=len(hits),
                    beyond=sum(max(map(abs,r['prefix']['origin']))>11*STEP for r in tape),
                    drift=mean(1000*abs(h['outgoing'][1]) for h in hits),
                    tilt=mean(abs(r['recovery']['blade']['tilt']) for r in rows),
                    starts=sum(r['gate'] is not None for r in rows),
                    second=sum(int(len(r['active'])>1 and r['active'][1]) for r in rows),
                    hits=sum(sum(r['active']) for r in rows))
    return {name:subset([r for r in groups[k] if r['offer'] in ids])
            for name,ids in dict(all=range(8),initial=[0],later=range(1,8),grip=[4,7]).items()}


def main():
    start = process_time()
    source = run.prior.ROOT/'results.json'
    reference_data = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,*map(Path,reference_data['pins']),
             Path(run.__file__).with_suffix('.cjs'),Path(audit.__file__),*[run.path(g) for g in range(4)]}
    groups,waits,signals = [dict({k:[] for k in ROLES},blade=reference_data[t]['blade'])
                            for t in ('groups','waits','signals')]
    holds = [r for r in reference_data['holds'] if r['role']=='blade']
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
            for data in (run,run.prior):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(data.path(g)) if r['role'] in groups})
            updates.append(writes)
            shifts.append(lessons)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),details=details(traces,groups,k)) for k,v in groups.items()}
    contrasts = {k:{b:audit.compare(k,b,groups,traces,waits,scores) for b in groups if k!=b} for k in ROLES}
    d = dict(statistics=scores,updates=updates,signals=signals,shifts=shifts,contrasts=contrasts,
             passed={k:all(contrasts[k]['blade']['checks'].values()) for k in ROLES})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
