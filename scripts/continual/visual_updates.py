"""CL989. Online optical calibration when a view can silently become stale."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import cross_view as base,one_lesson

ROOT = Path('artifacts/cl989_visual_updates')
ROLES = ('chain','relay','overwrite','filter')
ORIGINAL = base.Memory
NOISE = .45**2


def overlap(g,block):
    return g%2==block


def offers(g):
    for j in range(11):
        key = dict(seed=98901+11*g+j,sign=(1,0,-1)[(2*j+g)%3],flex=bool((g+j+j//2)%2),
                   mode='slow' if g%2 else 'roll',swap=False)
        phase = (j-1)%5
        block = int(j>=6)
        original = j in (0,5,10)
        angle = np.random.default_rng(989000+key['seed']).uniform(.5,2.35)*(-1)**(g+j+j//4)
        level = None if phase==0 else (.74,.83)[(phase+block+g//2)%2]
        offset = 0. if original or phase==0 else (2.45-.1*g)*(-1)**(block+g//2)
        scene = 0 if original else j-int(phase==1 and overlap(g,block))
        place = ((g+3*j+1)%4,4600+11*g+scene)
        rng = np.random.default_rng(989500+key['seed'])
        y,z = base.pivot.fit.displacement(angle-offset,.09+.006*g)
        wrist = ((g+1)%4,.009*(-1)**(g//2)+y+rng.uniform(-.004,.004),
                 .005*(-1)**g+z+rng.uniform(-.003,.003),-1.9*(-1)**g)
        yield (key,level,angle,j),place,wrist,offset


class Filter:
    def __init__(self,blend):
        self.blend = blend
        self.entries = []

    def read(self,edges,fallback):
        assert len(edges)==len(self.entries)
        for k in ('side','wrist'):
            for i in reversed(range(len(edges))):
                if edges[i][k] is None or self.entries[i] is None:
                    continue
                value,var = self.entries[i]
                return dict(estimate=value+edges[i][k],source=i,method=k,variance=var+NOISE)
        return dict(estimate=fallback,source=None,method='fixed',variance=None)

    def update(self,cue,lesson,origin):
        predicted,var = cue['estimate'],cue['variance']
        after = lesson['adjusted']
        entry = None if var is None else (predicted,var)
        if after is not None:
            value = after-sum(origin)
            if self.blend and var is not None:
                error = value-predicted
                prior = max(var,error**2-NOISE)
                gain = prior/(prior+NOISE)
                entry = (predicted+gain*error,gain*NOISE)
            else:
                entry = (value,NOISE)
        self.entries.append(entry)


def memory(mode):
    if mode=='chain':
        return ORIGINAL(mode)
    if mode=='relay':
        return one_lesson.Memory(mode)
    return Filter(mode=='filter')


def path(g):
    return ROOT/f'part-{g}.json.gz'


if __name__=='__main__':
    with patch.multiple(base,ROOT=ROOT,ROLES=ROLES,Memory=memory,offers=offers):
        base.generate(int(sys.argv[1]))
