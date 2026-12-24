"""CL972. Learn calibration by experience across camera and grip changes."""
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
import sys
from time import process_time
from unittest.mock import patch

from . import drift_scene as scene
from .drift_scene import vision,throw,pilot
from .relative_grip import job,trial,sim,policy,target,PRIOR

ROOT = Path('artifacts/cl972_scene_play')
ROLES = ('combined','first','raw','gravity','pooled','zero')
ROLLS = (-9.,6.,-3.,10.)


def offers(g):
    for j,(cam,room,grip) in enumerate(((0,0,0),(0,0,1),(1,0,1),(2,0,0),
                                        (2,1,1),(0,1,0),(2,0,1),(0,0,1),(0,0,1))):
        key = dict(seed=97201+9*g+j,sign=(1,0,-1)[(g+2*j)%3],flex=bool((g+j//2)%2),
                   mode='slow' if g%2==0 else 'roll',swap=False)
        level = None if j==8 else (.74,.83)[(j+g//2)%2]
        angle = ((-1.5,2.25) if g<2 else (-2.25,1.5))[grip]*(-1)**g
        yield (key,level,angle,j),((g+cam)%4,2700+2*g+room)


@contextmanager
def view(g,camera,room):
    # Retain the CL864 shutter, wrist, loss and delay distributions.
    original = vision.study.view
    with patch.object(vision.study,'view',lambda *_:original(camera,room,ROLLS)),job.room.view(g):
        yield


class Memory:
    def __init__(self,role,slope):
        self.role = role
        self.slope = slope
        self.offsets = []
        self.arcs = []
        self.pooled = pilot.Offset('broad')

    def read(self,key,angles):
        visual = median(angles) if angles else None
        vertical,match = vision.recall(self.arcs,key,angles)
        preds,hits = scene.predict(self.offsets,key,visual,self.pooled.read(visual),vertical['bank'])
        return dict(estimate=preds[self.role],visual=visual,matched=len(hits),
                    gravity=match,offsets=len(self.offsets),arcs=len(self.arcs))

    def update(self,key,visual,origin,trace,detections):
        lesson = throw.learn(detections,self.slope)
        self.pooled.update(visual,origin,lesson)
        self.arcs = vision.learn(self.arcs,key,trace)
        if visual is not None and lesson['adjusted'] is not None:
            self.offsets.append(dict(key=key,offset=lesson['adjusted']-sum(origin)-visual,
                                     raw=lesson['original']-sum(origin)-visual))
        return lesson


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(PRIOR.read_text())['slope']
    memory = {k:Memory(k,slope) for k in ROLES}
    rows = []
    with (job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for (key,level,angle,j),place in offers(g):
            cache = {}
            with view(g,*place):
                angles,image = vision.observe(key,angle,level)
                with job.run.exposure_cache.shared():
                    for k,m in memory.items():
                        cue = m.read(image,angles)
                        tag = target(cue['estimate'])
                        if tag not in cache:
                            controller = policy(engine,g)
                            with job.pair.stream(controller) as act:
                                args = (key,level,angle,j,k,cue['estimate'])
                                cache[tag] = job.run.base.issue(args,controller,act,model,59 if level is None else 239)
                        r = cache[tag]
                        lesson = m.update(image,cue['visual'],r['prefix']['origin'],r['trace'],r['detections'])
                        rows.append(dict(r,role=k,estimate=cue['estimate'],source=r['role'],lesson=lesson,
                                         cue=cue,drift=lesson['drift']))
                        print(g,key['seed'],k,r['role'],tag,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
