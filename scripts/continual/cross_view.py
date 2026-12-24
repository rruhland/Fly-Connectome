"""CL987. Transfer a public optical correction through a simultaneous observation."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import failure_transfer as source,roll_gap as motor,unseen_mount
from .failure_transfer import job,learn,sim,target,throw,trial,PRIOR,pivot
from .mount_recall import vision

ROOT = Path('artifacts/cl987_cross_view')
ROLES = ('chain','direct','first','recent','fixed')


def offers(g):
    # The two unlabelled observations are ordinary empty Ready exposures
    # before held descents. The controller receives no pause or switch flag.
    for j,(scene,shift) in enumerate([(0,0),(1,0),(1,1),(2,1),(3,1),(0,0),
                                         (4,0),(4,-1),(5,-1),(0,0),(6,0)]):
        seed = 98701+11*g+j
        key = dict(seed=seed,sign=(-1,1,0)[(g+j)%3],flex=bool((g+j)%2),
                   mode='slow' if g%2==0 else 'roll',swap=False)
        level = None if j in (1,6) else (.74,.83)[(j+j//3+g//2)%2]
        rng = np.random.default_rng(987000+seed)
        angle = rng.uniform(.65,2.3)*(-1)**(g+j)
        offset = shift*(2.2+.15*g)*(-1)**g
        y,z = pivot.fit.displacement(angle-offset,.096)
        wrist = ((g+2)%4,.007*(-1)**g+y+rng.uniform(-.003,.003),
                 -.006*(-1)**(g//2)+z+rng.uniform(-.002,.002),1.4*(-1)**(g+g//2))
        place = ((3*g+j)%4,4400+7*g+scene)
        yield (key,level,angle,j),place,wrist,offset


@contextmanager
def view(g,key,place,wrist,offset):
    # Rotate the attachment relative to the hand at every exposure.
    with learn.view(g,key,place,wrist):
        original = sim.motor.prior.rig_for
        R = unseen_mount.rotation(offset)
        def rig_for(mode,flex):
            rig,sensor = original(mode,flex)
            class Shifted(type(rig)):
                def wrist(self,frame):
                    return super().wrist(replace(frame,rotation=frame.rotation@R))
            return Shifted(**vars(rig)),sensor
        with patch.object(sim.motor.prior,'rig_for',rig_for):
            yield


def observe(key,level,angle):
    x = learn.observe(key,level,angle)
    angles,image = vision.observe(key,angle,level)
    return dict(x=x,visual=median(angles) if angles else None,image=image)


def links(current,previous,model):
    edges = []
    for old in previous:
        w,s = None,None
        if old['x'] and current['x']:
            delta = np.subtract(current['x'],old['x'])
            if pivot.fit.probability(model,delta)>=.5:
                w = float(delta@model['slope'])
        if old['visual'] is not None and current['visual'] is not None:
            hit = vision.register(old['image'],current['image'])
            if hit:
                s = current['visual']-old['visual']-hit['rotation']
        edges.append(dict(wrist=w,side=s))
    return edges


class Memory:
    """Each carried estimate has either a measured root or a single intermediate."""
    def __init__(self,role):
        self.role = role
        self.entries = []

    def read(self,edges,fallback):
        assert len(edges)==len(self.entries)
        order = {'chain':('side','bridge_side','wrist','bridge_wrist'),
                 'direct':('side','wrist'),'first':('wrist',),'recent':('wrist',),'fixed':()}[self.role]
        indices = range(len(edges))
        for name in order:
            channel = name.split('_')[-1]
            for i in indices if self.role=='first' else reversed(indices):
                value,via = self.entries[i]
                diff = edges[i][channel]
                if value is None or diff is None:
                    continue
                if name==channel and via is None or name!=channel and via and via!=channel:
                    return dict(estimate=value+diff,source=i,method=name)
        return dict(estimate=fallback,source=None,method='fixed')

    def update(self,cue,lesson,origin):
        if lesson['adjusted'] is not None:
            self.entries.append((lesson['adjusted']-sum(origin),None))
        elif self.role=='chain' and cue['method'] in ('side','wrist'):
            self.entries.append((cue['estimate'],cue['method']))
        else:
            self.entries.append((None,None))


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    old = json.loads(learn.MODEL.read_text())
    model = json.loads(pivot.SOURCE.read_text())['model']
    slope = json.loads(PRIOR.read_text())['slope']
    memories = {k:Memory(k) for k in ROLES}
    rows,previous = [],[]
    with (job.pair.host.delivery(cutoff),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine):
        for (key,level,angle,j),place,wrist,offset in offers(g):
            cache = {}
            with view(g,key,place,wrist,offset),job.run.exposure_cache.shared():
                current = observe(key,level,angle)
                edges = links(current,previous,model)
                previous.append(current)
                fallback = learn.estimate(old,[],current['x'],'fixed')
                for k,m in memories.items():
                    cue = m.read(edges,fallback)
                    est = cue['estimate']
                    tag = target(est)
                    if tag not in cache:
                        controller = motor.policy(engine,g,'retain')
                        with job.pair.stream(controller) as act:
                            args = key,level,angle,j,k,est
                            cache[tag] = job.run.base.issue(args,controller,act,body,59)
                    r = cache[tag]
                    lesson = throw.learn(r['detections'],slope)
                    rows.append(dict(r,role=k,source=r['role'],estimate=est,cue=cue,lesson=lesson,
                                     drift=lesson['drift'],edges=edges))
                    m.update(cue,lesson,r['prefix']['origin'])
                    print(g,key['seed'],k,cue['method'],tag,r['role'],len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))
