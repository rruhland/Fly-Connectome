"""CL1276. Replace the mean historical tool response with a camera estimate."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import elbow_play as previous,blade_learning as learn
from .elbow_play import play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level,prior

ROOT = Path('artifacts/cl1276_fitted_play')
ROLES = ('local','startup','wrong')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def filter_for(modes):
    # A one mm ramp over the first interval, then a constant hold.
    t = np.arange(31)/30
    x = np.zeros_like(t)
    for w,d,g in modes:
        x -= 30*g*np.exp(-d*t)*np.sin(w*t)/w
    return np.diff(x).tolist()


def donor(g):
    r = play.sim.play.read(previous.path(g^1))[0]
    return learn.setup(r['warm'],r['calibration'],r['delay_ms']).model()


@contextmanager
def setup(g):
    with prior.setup(g):
        initial = play.Calibration
        class Calibration(initial):
            def __init__(self,k):
                super().__init__('balanced')
                self.blade_condition = k
                if k=='startup':
                    self.method = 'startup'

            def calibrate(self,q,frames):
                super().calibrate(q,frames)
                b = learn.Blade()
                assert b.update([x[1:4] for x in q],frames,self.age)
                self.fit = donor(g) if self.blade_condition=='wrong' else b.model()

        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,displacement=filter_for(learner.fit))
                return engine(header,sample)
            with inner(send,g,item,last,learner) as out:
                out[0].update(blade_fit=list(map(list,learner.fit)))
                yield out
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Calibration,SCRIPT='fitted_play',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
