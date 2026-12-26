"""CL1471. Matched attribution controls for the initially unspun subgroup."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import second_impulse as pilot
from .second_impulse import base

ROOT = Path('artifacts/cl1471_posture_control')
MODES = ('constant','exchange')
PANEL = 'cl1434'


def schedule(mode,g):
    if mode=='constant':
        return [0.]+[-1.]*8
    if mode!='exchange' or g not in range(4):
        raise ValueError('Unknown control')
    source = json.loads((pilot.ROOT/'results.json').read_text())['results']['still'][PANEL]
    first = base.original.FIRST+9*(g^1)
    data = [source['offsets'][str(i)] for i in range(first,first+8)]
    # Recompute the last stored correction, used only during the held offer.
    total,count = 0.,1
    for i in range(first,first+8):
        v = source['lessons'][str(i)]
        if v is not None:
            correction = .5*(total/count+pilot.math.degrees(v/3))
            total += min(2.5,max(-2.5,correction))
            count += 1
    return [*data,total/count]


class Control:
    def __init__(self,offsets):
        self.offsets = offsets
        self.index = 0

    def read(self):
        return self.offsets[self.index]

    def learn(self,marks):
        self.index += 1


@contextmanager
def setting(mode,state=None):
    with pilot.setting('still'):
        original = base.condition
        @contextmanager
        def condition(panel,name):
            with original(panel,name) as run:
                setup = run.setup
                @contextmanager
                def active(g):
                    memory = Control(schedule(mode,g))
                    if state is not None:
                        state['memory'] = memory
                        state['group'] = g
                    with patch.object(pilot,'Calibration',lambda:memory),setup(g):
                        yield
                with patch.object(run,'setup',active):
                    yield run
        with patch.multiple(base,ROOT=ROOT/mode,condition=condition):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setting(MODES[slot//4]):
        base.generate(slot%4)
