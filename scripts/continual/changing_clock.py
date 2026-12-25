"""CL1029. Carry a clock inferred from actual movement, without an extra probe."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import play_clock as model
from .session_clock import source,clock,play,sim,start,Memory

ROOT = Path('artifacts/cl1029_changing_clock')
ROLES = ('adapt','startup')
SHIFTS = (0,0,15,15,15,15,-12,-12,-12,-12,0,0,0)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1029000+g)
    for (key,level,a,j),(p,seed),wrist,offset in source.offers(g):
        key = dict(key,seed=102901+13*g+j)
        cam = (wrist[0],wrist[1]+rng.uniform(-.003,.003),wrist[2]+rng.uniform(-.003,.003),wrist[3])
        yield (key,level,a+rng.uniform(-.23,.23),j),(p,seed+1000),cam,offset


@contextmanager
def sensor_shift(shift):
    original = sim.play.desk.optics.Stream
    class Stream(original):
        def __init__(self,rig,sensor,wrist,seed):
            if not wrist:
                sensor = replace(sensor,age=sensor.age+shift*.001)
                assert sensor.age>sensor.shutter/2
            super().__init__(rig,sensor,wrist,seed)
    with patch.object(sim.play.desk.optics,'Stream',Stream):
        yield


def observe(w,sensor,seed,stops,q):
    from .desk_marks import black_face
    stream = sim.play.desk.optics.Stream(w.rig,sensor,False,seed+100000)
    frames,views = [],[[] for _ in stops]
    assert len(q)==stops[-1]
    for i in range(4,len(q)):
        stamp = w.times[0]+i/30
        assert w.times[0]<=min(sensor.exposure(stamp))<=max(sensor.exposure(stamp))<=stamp<=w.times[-1]
        image = stream.image(stamp,lambda t:replace(w.sample(t),ball=None,fingers=None))
        stream.index += 1
        center,shape = black_face(image)
        if shape is None:
            continue
        frames.append([i/30,*map(float,center)])
        for end,view in zip(stops,views,strict=True):
            if end-5<=i<end:
                a = start.fit.earlier.scene.visual_level.ellipse(shape)
                if a is not None:
                    view.append([*center,a,*np.sqrt(np.linalg.eigvalsh(shape))])
    return frames,views


class Timing(Memory):
    def __init__(self,role):
        super().__init__('nearest')
        self.adapt = role=='adapt'
        self.taps = self.age = self.start_age = None

    def calibrate(self,q,frames):
        self.age = self.start_age = clock.prior.infer(clock.coordinates(q),frames)

    def finish(self,trace,first):
        if not self.adapt:
            return
        # Only frames actually received by the policy, through the last tick.
        data = model.observe(trace,0,2.,0.)
        if np.ptp(data[1])<5:
            return
        if first:
            self.taps = model.learn(data,self.start_age)
        elif self.taps is not None:
            v = model.read(data,self.start_age,self.taps,[self.taps])['learned']
            self.age = max(20,min(v,80))


@contextmanager
def episode(engine,g,item,last,learner):
    q,frames,trace = [],[],[]
    def capture(w,sensor,seed,stops):
        marks,views = observe(w,sensor,seed,stops,q)
        frames.extend(marks)
        learner.calibrate(q,marks)
        return views
    def send(header,sample):
        if sample is not None and 'delay' in sample:
            assert sample['delay']==.050
            sample = dict(sample,delay=learner.age*.001)
        out = engine(header,sample)
        if header and header.get('pause'):
            q.extend(t['encoder'] for t in out['warm'])
        if sample is not None:
            trace.append(dict(obs=dict(now=sample['now'],frames=sample['frames']),encoder=out['encoder']))
        return out
    shift = SHIFTS[item[0][3]]*(-1)**g
    with (sensor_shift(shift),patch.object(start,'images',capture),
          source.base.episode(send,g,item,last,learner) as (initial,act,worlds)):
        initial.update(calibration=frames if last is None else None,delay_ms=learner.age)
        yield initial,act,worlds
        assert len(trace)==75
        learner.finish(trace,last is None)


def study():
    return patch.multiple(play,ROOT=ROOT,SCRIPT='changing_clock',ROLES=ROLES,
                          Calibration=Timing,episode=episode,offers=offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
