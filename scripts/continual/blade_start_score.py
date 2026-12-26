"""CL1150. First attempt and uninterrupted subsequent play with a stationary camera."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import blade_start as run,blade_roll_score as blade,clear_desk_score as prior,learn_vertical as moving
from .blade_start import ROOT,ROLES,source
from .clear_desk_score import sim,matched,base,stats,pilot


def verify(g):
    start = process_time()
    with patch.multiple(prior,run=run,ROLES=ROLES):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(source.path(g)) if r['role']=='carry']
    assert rows[0]['leveling']['raw']['center']==ref[0]['detections'][0]['face'][:2]
    for r,s in zip(rows,ref,strict=True):
        assert all(r[x]==s[x] for x in ('seed','warm','offer','level','angle','mode','sign'))
    angles = [blade.check_view(r,'blade',[]) for r in rows]
    return records,writes,signals,angles,process_time()-start


def first(rows):
    starts = [r for r in rows if r['offer']==0]
    assert len(starts)==4
    return dict(starts=sum(r['gate'] is not None for r in starts),
                second=sum(int(len(r['active'])>1 and r['active'][1]) for r in starts),
                active=sum(sum(r['active']) for r in starts))


def main():
    start = process_time()
    earlier = moving.ROOT/'results.json'
    reference = json.loads(earlier.read_text())
    cue = run.player.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',earlier,cue,
             *map(Path,json.loads(cue.read_text())['pins']),*map(Path,reference['pins']),
             *[run.path(g) for g in range(4)]}
    refs = ('carry','update')
    groups,waits,signals = [dict(blade=[],**{k:reference[t][k] for k in refs}) for t in ('groups','waits','signals')]
    holds = [r for r in reference['holds'] if r['role'] in refs]
    traces,updates,angles,cpu = {},[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,visual,measurements,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            signals['blade'].extend(visual['blade'])
            for data in (run,source,moving):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(data.path(g)) if r['role'] in groups})
            updates.append(writes)
            angles.append(measurements)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),initial=first(v)) for k,v in groups.items()}
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    contrasts = {k:matched.contrast('blade',k,groups,traces,waits) for k in refs}
    for k,c in contrasts.items():
        m = c['motion']
        changes = c['changes']
        c['checks'] = dict(first=all(scores['blade']['initial'][f]>scores[k]['initial'][f] for f in ('starts','second')),
                           hits=changes['active']['drop_best_group']>0,
                           retained=all(not changes[t]['losses'] for t in ('second','pair')),
                           quiet=set(scores['blade']['sustained'])<=set(scores[k]['sustained']),
                           smooth=all(m['blade'][f]<=1.1*m[k][f] for f in ('jerk','fast')))
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,angles=angles,passed=all(all(c['checks'].values()) for c in contrasts.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['initial'],s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
