"""CL984. One ordinary experience followed by matched, changed attempts."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import pivot_play as pivot
from .mount_play import job, learn, policy, sim, target, throw, trial, PRIOR

ROOT = Path('artifacts/cl984_failure_transfer')
ROLES = ('recall','fixed')


def offers(g):
    for j in range(13):
        # The held descent reuses the last mount.
        i = min(j//2,5)
        family = np.random.default_rng(984000+6*g+i)
        dy,dz,pitch,lever = family.uniform([-.015,-.010,-2.5,.08],[.015,.010,2.5,.12])
        seed = 98401+13*g+j
        rng = np.random.default_rng(9840000+seed)
        angle = rng.uniform(1.,2.5)*(-1)**(i+j+g)
        y,z = pivot.fit.displacement(angle,lever)
        wrist = ((3*g+i)%4,dy+y+rng.uniform(-.006,.006),dz+z+rng.uniform(-.003,.003),pitch)
        key = dict(seed=seed,sign=(0,-1,1)[(j+g)%3],flex=bool((g+i+j)%2),
                   mode='roll' if g%2 else 'slow',swap=False)
        level = None if j==12 else (.74,.83)[(g//2+i+j)%2]
        yield (key,level,angle,j),((g+3*j)%4,3800+13*g+j),wrist


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    model = json.loads(pivot.SOURCE.read_text())['model']
    old = json.loads(learn.MODEL.read_text())
    slope = json.loads(PRIOR.read_text())['slope']
    memory = []
    rows = []
    with (job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for (key,level,angle,j),place,wrist in offers(g):
            if level is not None and j%2==0:
                memory.clear()
            cache = {}
            with learn.view(g,key,place,wrist),job.run.exposure_cache.shared():
                x = learn.observe(key,level,angle)
                for k in ROLES:
                    entries = memory if k=='recall' else []
                    est = pivot.read(model,old,entries,x,'first')
                    tag = target(est)
                    if tag not in cache:
                        controller = policy(engine,g)
                        with job.pair.stream(controller) as act:
                            args = key,level,angle,j,k,est
                            cache[tag] = job.run.base.issue(args,controller,act,body,59)
                    r = cache[tag]
                    lesson = throw.learn(r['detections'],slope)
                    rows.append(dict(r,role=k,estimate=est,source=r['role'],lesson=lesson,x=x,
                                     stored=len(entries),drift=lesson['drift']))
                    if k=='recall' and x and lesson['adjusted'] is not None:
                        memory.append((x,lesson['adjusted']-sum(r['prefix']['origin'])))
                    print(g,key['seed'],k,r['role'],tag,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
