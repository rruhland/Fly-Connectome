"""CL981. Transfer a visual reference learned from earlier physical outcomes."""
import json
import math
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import mount_recall as learn
from .mount_recall import scene,job,sim
from .scene_play import policy,throw,trial,target,PRIOR

ROOT = Path('artifacts/cl981_mount_play')
ROLES = ('recall','first','raw','pooled','latest','fixed','zero')


def offers(g):
    for j in range(9):
        b = (j//2)%2
        key = dict(seed=98101+9*g+j,sign=(0,1,-1)[(2*g+j)%3],flex=bool((g+j+j//2)%2),
                   mode='roll' if g%2 else 'slow',swap=False)
        level = None if j==8 else (.74,.83)[(g//2+j+j//2)%2]
        angle = (-1.75,2.,1.25,-2.25,1.75,-1.25,-2.,1.5,1.5)[j]*(-1)**g
        wrist = ((3*g+1+b)%4,.009*(-1)**(b+g//2),.006*(-1)**(b+g),1.75*(-1)**(g//2+g+b))
        yield (key,level,angle,j),((g+3*j)%4,3200+g*9+j),wrist


def read(model,entries,x,k):
    if k!='first':
        return learn.estimate(model,entries,x,k)
    if x:
        for old,y in entries:
            delta = x[0]-old[0]
            d = np.subtract(x[2:],old[2:])-np.multiply(model['projection'],delta)
            if d@model['precision']@d<=4:
                return y+delta*model['slope']
    return learn.estimate(model,[],x,'fixed')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    model = json.loads(learn.MODEL.read_text())
    slope = json.loads(PRIOR.read_text())['slope']
    memory = {k:[] for k in ROLES}
    rows = []
    with (job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for (key,level,angle,j),place,wrist in offers(g):
            cache = {}
            with learn.view(g,key,place,wrist),job.run.exposure_cache.shared():
                x = learn.observe(key,level,angle)
                for k,entries in memory.items():
                    est = read(model,entries,x,k)
                    tag = target(est)
                    if tag not in cache:
                        controller = policy(engine,g)
                        with job.pair.stream(controller) as act:
                            args = key,level,angle,j,k,est
                            cache[tag] = job.run.base.issue(args,controller,act,body,59 if level is None else 239)
                    r = cache[tag]
                    lesson = throw.learn(r['detections'],slope)
                    rows.append(dict(r,role=k,estimate=est,source=r['role'],lesson=lesson,x=x,stored=len(entries),
                                     drift=lesson['drift']))
                    if x and lesson['adjusted'] is not None:
                        entries.append((x,lesson['adjusted']-sum(r['prefix']['origin'])))
                    print(g,key['seed'],k,r['role'],tag,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
