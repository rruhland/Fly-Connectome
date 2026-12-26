"""CL1135. Learn residual pitch from a post-strike camera measurement."""
from contextlib import contextmanager
import json
from math import degrees,sqrt
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

from . import changed_ball as old, image_shear as camera
from .changed_ball import play,desk,NOISE,SOURCES

ROOT = Path('artifacts/cl1135_exit_memory')
GRAVITY = ROOT.parent/'cl666_motion_frame/results.json'
ROLES = ('online','first')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def measure(marks):
    drop = camera.track.spot.Drop(camera.track.spot.History())
    visible = []
    low = second = None
    for m in marks:
        drop.observe(m.read,m.frame,m.gap,m.dx)
        if m.read<0 or None in (m.gap,m.dx):
            continue
        if visible and m.frame-visible[-1].frame>85 and low is not None:
            return None
        visible.append(m)
        if low is None and 'first_ms' in drop.result:
            low = len(visible)-2
        if 'target' in drop.result and second is None:
            second = len(visible)-2
        if second is None:
            continue
        a = visible[second]
        dt = m.frame-a.frame
        if dt>=85:
            axis = camera.Axis()
            axis.update(visible[low:second+1])
            if axis.n and dt<=170:
                speed = 20*(m.dx-a.dx-axis.slope*(m.gap-a.gap))/dt
                return dict(speed=speed,slope=axis.slope,low=a.frame,read=m.read,span=dt)
            return None
    return None


def clip(x):
    return min(4.,max(-4.,x))


class Memory(old.Memory):
    def __init__(self,role,g):
        super().__init__('shared',old.old.restore(SOURCES[g],'population'))
        self.continuing = role=='online'
        gravity = -json.loads(GRAVITY.read_text())['symmetric'][0][3]
        self.gain = degrees(1/(2*sqrt(2*gravity*.16)))
        self.offsets = [0.]

    def correction(self):
        return clip(mean(self.offsets))

    def learn(self,lesson):
        if lesson and (self.continuing or len(self.offsets)==1):
            self.offsets.append(self.correction()-self.gain*lesson['speed'])


@contextmanager
def episode(engine,g,item,last,learner):
    sensor = play.sim.motor.shaft_view
    history = []
    correction = learner.correction()
    class Side(sensor.Shaft):
        def observe(self,mark,packet):
            super().observe(mark,packet)
            history.append(mark)
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,exitCorrection=correction)
        return engine(header,sample)
    with patch.object(sensor,'Shaft',Side),old.episode(send,g,item,last,learner) as result:
        result[0].update(exit_correction=correction)
        yield result
    _,marks = camera.marks(dict(detections=history,seed=0))
    learner.learn(measure(marks))


@contextmanager
def setup(g):
    with old.setup(g),patch.multiple(play,ROOT=ROOT,SCRIPT='exit_memory',ROLES=ROLES,
                                      Calibration=lambda role:Memory(role,g),episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
