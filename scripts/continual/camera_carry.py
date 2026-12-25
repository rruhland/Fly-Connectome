"""CL1006. Preserve the first active estimate as an anchor for flight learning."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import motion_start as start, retrieve_view as measured
from .session_play import sim,job,trial
from .motion_start import play

ROOT = Path('artifacts/cl1006_camera_carry')
ROLES = ('nearest','recent','anchor','fixed')
ORIGINAL = play.episode
WRIST = play.empty_observation
SCHEDULE = ('AABBCCDDAA','AADDCCBBAA')*2


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1006000+g)
    for j,c in enumerate(SCHEDULE[g]+'A'):
        grip,lens = c in 'BC',c in 'CD'
        key = dict(seed=100601+11*g+j,sign=(1,-1,-1,1)[g],flex=g>=2,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        level = None if j==10 else (.74,.83)[(g+j+j//2)%2]
        a = (-1)**(g//2)*(2.38-.2*g)
        angle = (-a if grip else a)+rng.uniform(-.23,.23)
        offset = (.7 if not lens else -1.65)*(-1)**g+rng.uniform(-.12,.12)
        y,z = play.pivot.fit.displacement(angle-offset,.093+.004*g)
        wrist = ((g+2*lens)%4,y+.008*(-1)**(g+lens)+rng.uniform(-.002,.002),
                 z+.005*(-1)**(g//2)+rng.uniform(-.002,.002),
                 1.65*(-1)**(g+lens)+rng.uniform(-.4,.4))
        yield (key,level,angle,j),((3*g+1)%4,6300+g),wrist,offset


def calibration():
    return start.fit.commands(json.loads((start.fit.ROOT/'results.json').read_text())['model']['axes'],'learned')


class Memory:
    def __init__(self,role):
        self.role = role
        self.direct = measured.Memory(role)
        self.anchor = measured.Memory('nearest')
        self.initial = None

    def read(self,x):
        if self.initial is None:
            self.initial = start.infer(x['views'],x['q'],'learn')['estimate']
            self.anchor.entries.append((x['wrist'],self.initial))
        if self.role in ('nearest','recent'):
            cue = self.direct.read(x['wrist'])
            if cue['source'] is not None:
                return dict(cue,method='flight')
        if self.role!='fixed':
            cue = self.anchor.read(x['wrist'])
            if cue['source'] is not None:
                return dict(estimate=cue['estimate'],source=None,method='relative')
        return dict(estimate=self.initial,source=None,method='fixed')

    def update(self,x,cue,lesson,origin):
        if self.role in ('nearest','recent'):
            self.direct.update(x['wrist'],cue,lesson,origin)


@contextmanager
def episode(engine,g,item,last,learner):
    if last is None:
        commands,stops = calibration()
    else:
        commands,stops = np.empty((0,5)),[]
    q = []
    def observe(header,sample):
        response = engine(header,sample)
        if header and header.get('pause'):
            q.extend(response['warm'][i-1]['encoder'] for i in stops)
        return response
    def images(w,sensor,seed):
        views = start.images(w,sensor,seed,stops) if stops else None
        return dict(wrist=WRIST(w,sensor,seed),q=q,views=views)
    with patch.multiple(play,warmup=lambda _:commands.tolist(),empty_observation=images):
        with ORIGINAL(observe,g,item,last,learner) as out:
            yield out


def study():
    return patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode,offers=offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
