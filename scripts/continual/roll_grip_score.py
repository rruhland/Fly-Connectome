"""CL1148. Verify camera corrections and compare play on new mounts."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import atan2,degrees
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
import numpy as np

from . import roll_grip as run,blade_roll_score as reference,clear_desk_score as prior
from .roll_grip import ROOT,ROLES
from .clear_desk_score import sim,matched,base,stats,pilot


def expected(g):
    values = []
    for (key,_,_,j),place,wrist,offset in run.offers(g):
        with (run.setup(g),run.prior.roll_scene(run.shift(g,j)),
              run.play.view(g,key,place,wrist,offset)):
            rig,_ = sim.motor.prior.rig_for(key['mode'],key['flex'])
            p,q = rig.table().project(np.array([[0.,0.,0.],[0.,0.,.18]]))
            dx,dy = p-q
            values.append(-degrees(atan2(dx,dy)))
    return values


def verify(g):
    start = process_time()
    with patch.multiple(prior,run=run,ROLES=ROLES):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    memory = {}
    target = expected(g)
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        errors = []
        values = []
        for j,r in enumerate(history):
            assert r['leveling']['raw']==rows[0]['leveling']['raw'] or j
            if k=='plain':
                receipt = r['leveling']
                assert receipt['angle']==0 and receipt['pred'] is None and receipt['n']==0
                assert r['fall']==reference.fit.fall_vertical.slope(r['detections'])
                if receipt['raw'] and r['detections'][0]['face']:
                    assert receipt['raw']['center']==r['detections'][0]['face'][:2]
                entry = dict(angle=0.,valid=bool(receipt['raw']),index=j,seed=r['seed'])
            else:
                entry = reference.check_view(r,k,errors)
            values.append(dict(entry,expected=target[j],error=abs(target[j]-entry['angle'])))
        memory[k] = values
    if 'adapt' in ROLES and 'pitch' in ROLES:
        assert next(r for r in rows if r['role']=='pitch')['trace']==next(r for r in rows if r['role']=='adapt')['trace']
    return records,writes,signals,memory,process_time()-start


def periods(rows,angles):
    def score(ids):
        v = [r for r in rows if r['offer'] in ids]
        e = [x for x in angles if x['index'] in ids]
        assert len(v)==len(e)
        return dict(n=len(v),starts=sum(r['gate'] is not None for r in v),valid=sum(x['valid'] for x in e),
                    error=mean(x['error'] for x in e),second=sum(int(len(r['active'])>1 and r['active'][1]) for r in v),
                    pair=sum(int(len(r['active'])>2 and all(r['active'][1:3])) for r in v),
                    hits=sum(sum(r['active']) for r in v))
    return {k:score(ids) for k,ids in dict(initial=[0],same=[1,3,5],camera=[2,6],grip=[4,7],
                                            restored=[7],later=range(1,8),all=range(8)).items()}


def evaluate(k,other,groups,traces,waits,scores):
    c = reference.compare(k,other,groups,traces,waits,scores)
    c['checks']['pairs'] = not c['changes']['pair']['losses']
    return c


def main():
    start = process_time()
    earlier = run.player.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',earlier,*map(Path,json.loads(earlier.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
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
    scores = {k:dict(stats(v,waits[k]),periods=periods(v,[e for g in angles for e in g[k]])) for k,v in groups.items()}
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    contrasts = {k:{b:evaluate(k,b,groups,traces,waits,scores) for b in groups if k!=b} for k in ROLES[1:]}
    passed = {k:all(c['plain']['checks'].values()) for k,c in contrasts.items()}
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,angles=angles,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
