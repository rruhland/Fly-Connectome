"""CL1012. Fresh mechanically continuous streams with independent external changes."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import camera_carry as base, view_control as control
from .camera_carry import play

ROOT = Path('artifacts/cl1012_variable_setup')
ROLES = ('nearest','shadow')
SCHEDULE = ('AAABBCDDDAAB','ADDDCCBBBAAD','AABBCCCDABBA','AADDCCBAAADD')
SIDE = ('000112223300','001111220003','011122003330','000112233300')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1012000+g)
    seq = SCHEDULE[g]
    for j,c in enumerate(seq+seq[-1]):
        side = int(SIDE[g][min(j,len(seq)-1)])
        grip,lens = c in 'BC',c in 'CD'
        key = dict(seed=101201+13*g+j,sign=(-1,1,1,-1)[g],flex=bool(g//2),
                   mode='slow' if g in (1,2) else 'roll',swap=False)
        level = None if j==len(seq) else (.74,.83)[int(rng.integers(2))]
        angle = (-1)**(g//2+grip)*(1.6+.31*g+.22*grip)+rng.uniform(-.26,.26)
        offset = (-1)**g*(-.45 if not lens else 1.78)+rng.uniform(-.18,.18)
        y,z = play.pivot.fit.displacement(angle-offset,.107-.005*g)
        wrist = ((g+1+2*lens)%4,y+.009*(-1)**(g+lens)+rng.uniform(-.003,.003),
                 z-.004*(-1)**(g//2)+rng.uniform(-.002,.002),
                 1.55*(-1)**(g+lens)+rng.uniform(-.6,.6))
        yield (key,level,angle,j),((g+side)%4,6600+4*g+side),wrist,offset


def memory(k):
    return base.Memory(k) if k=='nearest' else control.Visual(k)


def study():
    return patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=memory,episode=base.episode,offers=offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
