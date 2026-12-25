"""CL1036. Measure both clocks during one previously requested empty movement."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import wrist_clock as fit,changing_clock as base
from .changing_clock import play,sim

ROOT = Path('artifacts/cl1036_dual_clock')
ROLES = ('separate','shared','nominal')
AGES = (68,31,34,65)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    for (key,level,a,j),place,wrist,offset in base.offers(g):
        if j>6:
            break
        key = dict(key,seed=103601+7*g+j)
        level = None if j==6 else (.74,.83)[(g+j)%2]
        yield (key,level,a,j),(place[0],place[1]+1000),wrist,offset


@contextmanager
def environment(g):
    import cv2
    optics = sim.play.desk.optics
    depth = (.72,1.4,.94,1.72)[g]
    wall = depth*np.array([[x,1,z] for x,z in [(-2,3),(2,3),(2,-.85),(-2,-.85)]])
    src = np.array([[0,0],[1199,0],[1199,899],[0,899]],np.float32)
    texture = fit.scene.scene_vertical.texture(103600+g)
    original = optics.paint
    def paint(image,camera,rig,frame):
        if camera.height==640:
            dst = camera.project(wall)
            mat = cv2.getPerspectiveTransform(src,dst.astype(np.float32))
            cv2.warpPerspective(texture,mat,(camera.width,camera.height),dst=image,borderValue=(166,)*3)
        original(image,camera,rig,frame)
    class Stream(optics.Stream):
        def __init__(self,rig,sensor,wrist,seed):
            super().__init__(rig,sensor,wrist,seed)
            self.jitter = np.random.default_rng(1001+seed)
        def image(self,stamp,sample):
            if self.wrist:
                age = (AGES[g]+self.jitter.uniform(-3,3))*.001
                self.sensor = replace(self.sensor,samples=3,age=age)
            return super().image(stamp,sample)
    with patch.multiple(optics,Stream=Stream,paint=paint):
        yield


def track(w,sensor,seed,n):
    stream = sim.play.desk.optics.Stream(w.rig,sensor,True,seed+430000)
    rng = np.random.default_rng(seed+440000)
    flow,marks = fit.Flow(),[]
    stamp = .11+rng.uniform(0,.032)
    while stamp<(n-1)/30:
        image = stream.image(w.times[0]+stamp,lambda t:replace(w.sample(t),ball=None,fingers=None))
        stream.index += 1
        xy = flow.add(image)
        if xy is not None:
            marks.append([stamp,*map(float,xy)])
        stamp += .048 if rng.random()<.12 else .032
    return marks


class Memory(base.Timing):
    def __init__(self,k):
        super().__init__('startup')
        self.condition = k
        self.wrist = None


@contextmanager
def episode(engine,g,item,last,learner):
    marks = []
    observe = base.observe
    def capture(w,sensor,seed,stops,q):
        marks.extend(track(w,sensor,seed,len(q)))
        learner.wrist = fit.estimate(q,marks)
        return observe(w,sensor,seed,stops,q)
    def selected():
        return dict(separate=learner.wrist,shared=learner.age,nominal=50)[learner.condition]
    def send(header,sample):
        if sample is not None and 'delay' in sample:
            sample = dict(sample,wristAge=selected()*.001)
        return engine(header,sample)
    with (environment(g),patch.object(base,'observe',capture),
          base.episode(send,g,item,last,learner) as (initial,act,worlds)):
        initial.update(wrist_marks=marks if last is None else None,wrist_ms=selected())
        yield initial,act,worlds


@contextmanager
def study():
    with (patch.object(base,'SHIFTS',(0,)*7),
          patch.multiple(play,ROOT=ROOT,SCRIPT='dual_clock',ROLES=ROLES,
                         Calibration=Memory,episode=episode,offers=offers)):
        yield


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
