"""CL1056. Four unfamiliar blade response spectra and new supervised sessions."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import blade_sessions as original
from .blade_sessions import play,blades,clocks,sim

ROOT = Path('artifacts/cl1056_unfamiliar_settling')
ROLES = ('nearest',)
TOOLS = ('double','long','quick','dual')
BLADES = dict(double=[(9.,2.,.28),(24.,5.,.41)],long=[(8.,1.6,.69)],
              quick=[(32.,7.,.61)],dual=[(17.,3.,.48),(39.,7.,.29)])
SCHEDULE = ('AADDCCDDAA','AABBCCBBAA')*2


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    for (key,level,a,j),place,wrist,offset in original.offers(g):
        key = dict(key,seed=105601+11*g+j)
        yield (key,level,a,j),(place[0],place[1]+1600),wrist,offset


@contextmanager
def study():
    with (patch.multiple(original,TOOLS=TOOLS,SCHEDULE=SCHEDULE),patch.object(blades,'BLADES',BLADES),
          patch.object(clocks,'AGES',(33,63,70,37)),original.study(),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers)):
        yield


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
