"""CL998. Repeated supervised offers without teleporting the arm between them."""
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import continuous_ready as previous, table_tool, visual_updates as calibration
from .cross_view import sim,job,trial,view,throw,PRIOR,motor,pivot

ROOT = Path('artifacts/cl998_session_play')
SCRIPT = 'session_play'
ROLES = ('filter','relay','last','level')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def warmup(g):
    row = sim.play.read(table_tool.source(g))['rows'][8]
    return list(table_tool.commands(row))


def offers(g):
    for j in range(7):
        seed = 99801+7*g+j
        rng = np.random.default_rng(998000+seed)
        second = j in (2,3)
        key = dict(seed=seed,sign=(-1,1,1,-1)[g],flex=bool(g%2),
                   mode='roll' if g//2 else 'slow',swap=False)
        level = None if j==6 else (.74,.83)[(g+j)%2]
        a = (1.85+.18*g)*(-1)**g
        angle = (-a if second else a)+rng.uniform(-.44,.44)
        offset = -a*(.2+.48*g) if second else 0.
        y,z = pivot.fit.displacement(angle-offset,.1)
        wrist = ((g+1)%4,y+.008*(-1)**g+rng.uniform(-.003,.003),
                 z+.005*(-1)**(g//2)+rng.uniform(-.002,.002),1.6*(-1)**g)
        place = ((3*g+j)%4,5600+7*g+j)
        yield (key,level,angle,j),place,wrist,offset


def empty_observation(w,sensor,seed):
    from .desk_marks import black_face
    stream = sim.play.desk.optics.Stream(w.rig,sensor,True,seed+210000)
    samples = []
    for i in range(5):
        stamp = -1.5-.008-(4-i)*.032
        assert max(sensor.exposure(stamp))<=stamp< w.times[-1]
        image = stream.image(stamp,lambda t:replace(w.sample(t),ball=None,fingers=None))
        stream.index += 1
        center,shape = black_face(image)
        if shape is not None:
            eig,v = np.linalg.eigh(shape)
            axis = v[:,0] if v[1,0]>=0 else -v[:,0]
            height = (center-np.array(image.shape[1::-1])/2)@axis
            samples.append([float(np.sqrt(eig[0]/eig[1])),float(height),*map(float,center),
                            float(np.sqrt(eig[1])),math.degrees(math.atan2(axis[0],axis[1]))])
    return [median(x) for x in zip(*samples)] if samples else None


class Calibration:
    def __init__(self,role):
        self.role = role
        self.model = json.loads(pivot.SOURCE.read_text())['model']
        self.prior = calibration.memory('relay' if role=='relay' else 'filter')
        self.past = []
        self.last = None

    def read(self,x):
        if self.role in ('level','last'):
            return dict(estimate=self.last if self.role=='last' and self.last is not None else 0.)
        edges = []
        for old in self.past:
            w = None
            if x and old:
                d = np.subtract(x,old)
                if pivot.fit.probability(self.model,d)>=.5:
                    w = float(d@self.model['slope'])
            edges.append(dict(wrist=w,side=None))
        return self.prior.read(edges,0.)

    def update(self,x,cue,lesson,origin):
        if self.role in ('filter','relay'):
            self.prior.update(cue,lesson,origin)
            self.past.append(x)
        if self.role=='last' and lesson['adjusted'] is not None:
            self.last = lesson['adjusted']-sum(origin)


def transfer(old,new,at):
    # All stored frames describe the gripper, before the renderer's grip offset.
    new.times = [at+(t-old.times[-1]) for t in old.times[-111:]]
    new.frames = [replace(f,ball=None,fingers=None) for f in old.frames[-111:]]
    new.flex = copy(old.flex)
    assert new.times[-1]==at and new.frames[-1].base is old.frames[-1].base


@contextmanager
def episode(engine,g,item,last,learner):
    (key,level,angle,j),place,wrist,offset = item
    assert (last is None)==(j==0)
    commands = warmup(g) if last is None else []
    pause = engine(dict(pause=True,commands=commands,sign=key['sign'],mechanics=job.run.alternate(g)),None)
    with view(g,key,place,wrist,offset),previous.ready.panel.mount(angle,level):
        rig,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
        w = sim.play.desk.World(rig,key['seed'],'drop')
        w.kind = 'empty'
        if last is None:
            w.times[0] = (-55-len(commands))/30.
            for i,t in enumerate(pause['warm'],-55-len(commands)):
                w.advance(i,t['steps'])
        else:
            transfer(last,w,-55/30)
        for i,t in enumerate(pause['idle'],-55):
            w.advance(i,t['steps'])
        assert w.times[-1]==-1.5
        x = empty_observation(w,sensor,key['seed'])
        cue = learner.read(x)
        policy = motor.policy(engine,g,'retain')
        prefix = job.run.base.panel.study.start(policy,key,cue['estimate'])
        for i,t in enumerate(prefix['prep'],-45):
            w.advance(i,t['steps'])
        assert w.times[-1]==-.5
        def compact(rows):
            return [{k:v for k,v in t.items() if k!='steps'} for t in rows]
        initial = dict(warm=compact(pause['warm']),idle=compact(pause['idle']),x=x,cue=cue,
                       prefix=dict(origin=prefix['origin'],prep=compact(prefix['prep'])))
        worlds = []
        class Next(sim.play.desk.World):
            def __init__(self,*args):
                super().__init__(*args)
                transfer(w,self,-.5)
                self.frames[-1] = replace(self.frames[-1],ball=self.start,fingers=self.start)
                worlds.append(self)
        with patch.object(sim.play.desk,'World',Next):
            yield initial,policy,worlds


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(PRIOR.read_text())['slope']
    rows = []
    with (previous.source.parent.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine):
        for role in ROLES:
            learner = Calibration(role)
            last = None
            for item in offers(g):
                key,level,angle,j = item[0]
                with episode(engine,g,item,last,learner) as (initial,policy,worlds),job.pair.stream(policy) as act:
                    out = sim.motor.offer(key,role,body,lambda header,obs:act(None,obs))
                    last, = worlds
                lesson = throw.learn(out['detections'],slope)
                learner.update(initial['x'],initial['cue'],lesson,initial['prefix']['origin'])
                rows.append(dict(out,**initial,level=level,angle=angle,offer=j,
                                 estimate=initial['cue']['estimate'],lesson=lesson))
                print(g,key['seed'],role,len(out['contacts']),out['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-begin)


if __name__=='__main__':
    generate(int(sys.argv[1]))
