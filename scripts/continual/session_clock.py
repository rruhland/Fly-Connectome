"""CL1025. Measure time alignment during the existing startup movement."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

from . import variable_setup as source, body_clock as clock
from .camera_carry import play,sim,start,Memory

ROOT = Path('artifacts/cl1025_session_clock')
ROLES = ('nearest',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def observe(w,sensor,seed,q):
    from .desk_marks import black_face
    stream = sim.play.desk.optics.Stream(w.rig,sensor,False,seed+310000)
    frames = []
    for i in range(4,len(q)):
        stamp = (i+.25)/30
        image = stream.image(w.times[0]+stamp,lambda t:replace(w.sample(t),ball=None,fingers=None))
        stream.index += 1
        center,shape = black_face(image)
        if shape is not None:
            frames.append([stamp,*map(float,center)])
    return dict(frames=frames,estimate=clock.prior.infer(clock.coordinates(q),frames))


@contextmanager
def study():
    images = start.images
    timing = {}
    q = []
    def capture(w,sensor,seed,stops):
        timing.update(observe(w,sensor,seed,q))
        return images(w,sensor,seed,stops)
    @contextmanager
    def episode(engine,g,item,last,learner):
        def send(header,sample):
            if header and header.get('pause'):
                out = engine(header,sample)
                q.extend(t['encoder'] for t in out['warm'])
                return out
            if sample is not None and 'delay' in sample:
                assert sample['delay']==.050
                sample = dict(sample,delay=timing['estimate']*.001)
            return engine(header,sample)
        with source.base.episode(send,g,item,last,learner) as (initial,act,worlds):
            initial.update(delay_ms=timing['estimate'],calibration=timing['frames'] if last is None else None)
            yield initial,act,worlds
    with (patch.object(start,'images',capture),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode,offers=source.offers)):
        yield


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
