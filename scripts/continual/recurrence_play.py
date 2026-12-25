"""CL1001. Irregular recurrence in mechanically continuous bounce sessions."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import session_play as play, retrieve_view as source

ROOT = Path('artifacts/cl1001_recurrence_play')
ROLES = ('nearest','recent','relay')
SCHEDULE = ('AABBBACCBA','ABBCCCAABA','AAABCCBBCA','AABCCABAAC')


def memory(role):
    return source.Original(role) if role=='relay' else source.Memory(role)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def warmup(g):
    row = play.sim.play.read(play.table_tool.source(g))['rows'][9]
    return list(play.table_tool.commands(row))


def offers(g):
    sequence = SCHEDULE[g]
    for j,c in enumerate(sequence+sequence[-1]):
        seed = 100101+11*g+j
        rng = np.random.default_rng(1001000+seed)
        key = dict(seed=seed, sign=(1,-1,-1,1)[g], flex=bool((g+g//2)%2),
                   mode='roll' if g in (0,3) else 'slow',swap=False)
        level = None if j==len(sequence) else float(rng.choice([.74,.83]))
        a = (2.55-.29*g)*(-1)**(g//2)
        angle = dict(A=a,B=-a,C=.27*(-1)**g)[c]+rng.uniform(-.38,.38)
        offset = dict(A=0.,B=-a*(.35+.43*g),C=1.5*(-1)**g)[c]+rng.uniform(-.15,.15)
        y,z = play.pivot.fit.displacement(angle-offset,.09+.007*g)
        camera = (g+2*int(c=='C'))%4
        wrist = (camera,y+.007*(-1)**g+rng.uniform(-.003,.003),
                 z+.006*(-1)**(g//2)+rng.uniform(-.002,.002),
                 1.75*(-1)**g+rng.uniform(-.55,.55))
        yield (key,level,angle,j),((g+3*j)%4,5900+11*g+j),wrist,offset


def study():
    return patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers,warmup=warmup,Calibration=memory)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
