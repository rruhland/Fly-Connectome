"""CL1147. Recompute orientation, prequential bias and uninterrupted motor updates."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
import numpy as np

from . import blade_roll_play as run,clear_desk_score as prior,camera_bump_score as previous
from .blade_roll_play import ROOT,ROLES,fit
from .clear_desk_score import sim,matched,base,stats,pilot


def check_view(r,k,errors):
    receipt = r['leveling']
    raw = receipt['raw']
    first = r['detections'][0]
    assert receipt['stamp']==first['gate']['stamp']<=first['gate']['read']<0
    bias = mean(errors) if errors else 0.
    assert receipt['n']==len(errors)
    assert abs(receipt['bias']-bias)<1.e-9
    if raw:
        _,vectors = np.linalg.eigh(raw['shape'])
        a = np.rad2deg(np.arctan2(*vectors[::-1,-1]))
        axis = (a+90)%180-90
        assert abs(axis-raw['angle'])<1.e-8
        tilt = sum(r['prefix']['prep'][-1]['encoder'][1:4])+r['estimate']
        pred = float(axis if k=='blade' else axis-tilt)
        assert abs(receipt['pred']-pred)<1.e-8
        rot = max(-15.,min(15.,pred+bias))
    else:
        assert receipt['pred'] is None
        rot = 0.
    assert abs(receipt['angle']-rot)<1.e-8
    cue = fit.fall_vertical.slope(r['detections'])
    assert r['fall']==cue
    if raw and cue and k=='adapt':
        errors.append(rot+cue['angle']-pred)
    return dict(seed=r['seed'],index=r['offer'],bias=bias,angle=rot,valid=bool(raw),
                residual=cue['angle'] if cue else None,at=first['gate']['read'])


def verify(g):
    start = process_time()
    with patch.multiple(prior,run=run,ROLES=ROLES):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    reference = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='none']
    memory = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        errors = []
        memory[k] = [check_view(r,k,errors) for r in history]
        if 'adapt' in ROLES and k=='pitch':
            assert history[0]['trace']==next(r for r in rows if r['role']=='adapt')['trace']
        raw = history[0]['leveling']['raw']
        if raw and reference[0]['detections'][0]['face']:
            assert raw['center']==reference[0]['detections'][0]['face'][:2]
    return records,writes,signals,memory,process_time()-start


def compare(k,ref,groups,traces,waits,scores):
    c = matched.contrast(k,ref,groups,traces,waits)
    changes = c['changes']
    m = c['motion']
    def transitions(name,g):
        return sum(bool(len(r['active'])>1 and r['active'][1]) for r in groups[name]
                   if r['group']==g and r['offer'] in (2,6))
    v = [transitions(k,g)-transitions(ref,g) for g in range(4)]
    c['transitions'] = v
    c['checks'] = dict(transitions=sum(v)>max(v),active=changes['active']['drop_best_group']>0,
                       pairs=changes['pair']['net']>=0,retained=not changes['second']['losses'],
                       quiet=set(scores[k]['sustained'])<=set(scores[ref]['sustained']),
                       smooth=all(m[k][f]<=1.1*m[ref][f] for f in ('jerk','fast')))
    return c


def main():
    start = process_time()
    earlier = run.prior.ROOT/'results.json'
    record = json.loads(earlier.read_text())
    files = {Path(__file__),Path(run.__file__),Path(fit.__file__),Path(prior.__file__),
             Path(previous.__file__),ROOT/'PROTOCOL.md',earlier,*map(Path,record['pins']),
             *[run.path(g) for g in range(4)]}
    refs = ('none','latest')
    groups,waits,signals = ({k:[] for k in ROLES} for _ in range(3))
    for v,t in zip((groups,waits,signals),('groups','waits','signals')):
        v.update({k:record[t][k] for k in refs})
    holds = [r for r in record['holds'] if r['role'] in refs]
    traces,updates,angles,cpu = {},[],[],0.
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
            for source in (run,run.prior):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(source.path(g)) if r['role'] in groups})
            updates.append(writes)
            angles.append(memory)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),periods=previous.phases(v)) for k,v in groups.items()}
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    contrasts = {k:{b:compare(k,b,groups,traces,waits,scores) for b in groups if k!=b} for k in ROLES}
    passed = {k:all(all(c[b]['checks'].values()) for b in refs) for k,c in contrasts.items()}
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,angles=angles,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
