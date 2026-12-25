"""CL992. A camera can slip together with the paddle between attempts."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import visual_updates as previous, descent_replay
from .visual_updates import base

ROOT = Path('artifacts/cl992_slip_history')
ROLES = ('filter','relay','erase')


def offers(g):
    for j in range(22):
        seed = 99201+22*g+j
        rng = np.random.default_rng(992000+seed)
        key = dict(seed=seed,sign=(1,-1,0)[(g+j)%3],flex=bool((g+j+j//2)%2),
                   mode='slow' if g%2 else 'roll',swap=False)
        level = (.74,.83)[(g//2+j)%2] if j<20 else None
        direction = 0 if j<6 or j>=17 else (-1 if 10<=j<14 else 1)
        offset = direction*(-1)**g*(1.9+.16*g)
        relative = rng.uniform(-.85,.85)
        y,z = base.pivot.fit.displacement(relative,.105-.004*g)
        wrist = ((3*g+1)%4,.008*(-1)**g+y+rng.uniform(-.003,.003),
                 -.007*(-1)**(g//2)+z+rng.uniform(-.002,.002),1.7*(-1)**g)
        scene = {14:8,17:1}.get(j,j)
        place = ((g+3*j)%4,5000+22*g+scene)
        yield (key,level,offset+relative,j),place,wrist,offset


class Erase(previous.Filter):
    def update(self,cue,lesson,origin):
        super().update(cue,lesson,origin)
        if lesson['adjusted'] is not None:
            self.entries[:-1] = [None]*(len(self.entries)-1)


def memory(mode):
    return Erase(True) if mode=='erase' else previous.memory(mode)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def guard():
    return patch.object(base.sim.motor.motion,'Identity',descent_replay.Checked)


if __name__=='__main__':
    with guard(),patch.multiple(base,ROOT=ROOT,ROLES=ROLES,Memory=memory,offers=offers):
        base.generate(int(sys.argv[1]))
