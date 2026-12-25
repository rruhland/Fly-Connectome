"""CL995. Replay both actions on each offer using a common factual history."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import slip_history as parent
from .slip_history import base

ROOT = Path('artifacts/cl995_failure_repeat')
ROLES = ('filter','omit')


def offers(g):
    shifts = (0.,2.35,-2.10,-1.30,2.55,0.)
    for j in range(13):
        seed = 99501+13*g+j
        rng = np.random.default_rng(995000+seed)
        block = min(j//2,5)
        direction = shifts[5-block if g//2 else block]*(-1)**g
        mount = np.random.default_rng(995900+7*g+(block%5))
        offset = direction+mount.uniform(-.48,.48)
        angle = direction+rng.uniform(-1.15,1.15)
        key = dict(seed=seed,sign=(1,0,-1)[(2*j+g)%3],flex=bool((j+block+g)%2),
                   mode='slow' if g%2==0 else 'roll',swap=False)
        level = (.74,.83)[(j+block+g//2)%2] if j<12 else None
        y,z = base.pivot.fit.displacement(angle-offset,.087+.008*g)
        wrist = ((g+3)%4,-.011*(-1)**g+y+rng.uniform(-.004,.004),
                 .005*(-1)**(g//2)+z+rng.uniform(-.003,.003),-1.1*(-1)**g)
        scene = 0 if j==10 else j
        place = ((g+j+1)%4,5300+13*g+scene)
        yield (key,level,angle,j),place,wrist,offset


def branches():
    """Before the factual update, save its alternate without the new lesson."""
    learner = parent.memory('filter')
    fork = parent.memory('filter')
    learn,observe = learner.update,fork.update

    def capture(cue,lesson,origin):
        fork.entries = learner.entries.copy()
        observe(cue,dict(adjusted=None),origin)
        learn(cue,lesson,origin)

    # The fork for this offer must be read before ingesting its actual result.
    learner.update = lambda *args: setattr(learner,'pending',args)
    fork.update = lambda *_: capture(*learner.pending)
    return dict(filter=learner,omit=fork)


def path(g):
    return ROOT/f'part-{g}.json.gz'


if __name__=='__main__':
    with parent.guard(),patch.multiple(base,ROOT=ROOT,ROLES=ROLES,Memory=branches().__getitem__,offers=offers):
        base.generate(int(sys.argv[1]))
