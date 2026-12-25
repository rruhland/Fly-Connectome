"""CL1009. Infer the persistent part of an external camera's pitch reading."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import mean,median
import sys
from unittest.mock import patch

from . import camera_carry as source
from .camera_carry import play,start

ROOT = Path('artifacts/cl1009_camera_offset')
ROLES = ('update','locked')


def measure(w,sensor,seed):
    from .desk_marks import black_face
    stream = play.sim.play.desk.optics.Stream(w.rig,sensor,False,seed+300000)
    slopes = []
    for i in range(5):
        stamp = -1.508-(4-i)*.032
        assert w.times[0]<=min(sensor.exposure(stamp))<=max(sensor.exposure(stamp))<=stamp<w.times[-1]
        image = stream.image(stamp,lambda t:replace(w.sample(t),ball=None,fingers=None))
        stream.index += 1
        _,shape = black_face(image)
        if shape is not None:
            slope = start.fit.earlier.scene.visual_level.ellipse(shape)
            if slope is not None:
                slopes.append(slope)
    return slopes


class Bias:
    def __init__(self,role):
        self.adapt = role=='update'
        self.backup = source.Memory('anchor')
        self.offsets = []

    def read(self,x):
        fallback = self.backup.read(x)
        value = None
        if len(x['slopes'])>=3:
            value = median(x['slopes'])-median(sum(q[1:4]) for q in x['idle'])
        if not self.offsets and value is not None:
            self.offsets.append(fallback['estimate']-value)
        if value is None or x['views'] is not None:
            return dict(estimate=fallback['estimate'],raw=value,method='anchor')
        return dict(estimate=value+mean(self.offsets),raw=value,method='bias')

    def update(self,x,cue,lesson,origin):
        if self.adapt and cue['raw'] is not None and lesson['adjusted'] is not None:
            self.offsets.append(lesson['adjusted']-sum(origin)-cue['raw'])


@contextmanager
def episode(engine,g,item,last,learner):
    q = []
    def observe(header,sample):
        out = engine(header,sample)
        if header and header.get('pause'):
            q.extend(r['encoder'] for r in out['idle'][-5:])
        return out
    original = source.WRIST
    def combined(w,sensor,seed):
        return dict(wrist=original(w,sensor,seed),slopes=measure(w,sensor,seed),idle=q)
    class Receive:
        def read(self,x):
            pair = x.pop('wrist')
            x.update(pair)
            return learner.read(x)
    with patch.object(source,'WRIST',combined):
        with source.episode(observe,g,item,last,Receive()) as out:
            yield out


def study():
    return patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Bias,episode=episode,offers=source.offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
