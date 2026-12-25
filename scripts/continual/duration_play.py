"""CL1043. Acquire or reuse the time correction, one update per offer."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import changing_clock as base,flight_duration as duration
from .changing_clock import play

ROOT = Path('artifacts/cl1043_duration_play')
ROLES = ('transfer','relearn')
GRAVITY = -json.loads(duration.vision.GRAVITY.read_text())['symmetric'][0][3]


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(base.Timing):
    def __init__(self,k):
        super().__init__('startup')
        self.change = k=='relearn'
        self.model = [0.,0.] if self.change else json.loads((duration.ROOT/'results.json').read_text())['source']

    def update_duration(self,trace):
        if self.change:
            # The camera produces NumPy heights. Restore the same scalar type
            # on JSON replay so Python 3.12 sums use identical rounding.
            def restore(obs):
                return dict(obs,samples=[dict(p,z=np.float64(p['z'])) if p else p for p in obs['samples']])
            packets = [dict(t,obs=restore(t['obs'])) for t in trace]
            labels = duration.lessons(packets,self.age*.001,GRAVITY)
            xx,xy = duration.stats(list(labels.values()))
            self.model[0] += xx
            self.model[1] += xy


@contextmanager
def episode(engine,g,item,last,learner):
    scale = 1+duration.slope(learner.model)
    trace = []
    def send(header,sample):
        if sample is not None and 'delay' in sample:
            sample = dict(sample,duration=scale)
        out = engine(header,sample)
        if sample is not None:
            trace.append(dict(obs=sample,**{k:out[k] for k in ('readout','stopped','opening','effect')}))
        return out
    with base.episode(send,g,item,last,learner) as (initial,act,worlds):
        initial.update(duration=scale)
        yield initial,act,worlds
        learner.update_duration(trace)


def study():
    return patch.multiple(play,ROOT=ROOT,SCRIPT='duration_play',ROLES=ROLES,
                          Calibration=Memory,episode=episode,offers=base.offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
