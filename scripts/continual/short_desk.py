"""CL1082. More difficult passive flights with an unknown fixed mount."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import relative_rebound as scene
from .relative_rebound import prior,play,source

ROOT = Path('artifacts/cl1082_short_desk')
ROLES = ('local','shadow')
ORDER = ('0123','1230','2301','3012')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    for (key,level,_,j),place,wrist,offset in scene.offers(g):
        rebound = None if level is None else (.45,.53,.61,.69)[int(ORDER[g][j//2])]
        yield (key,rebound,2.5+.5*g,j),place,wrist,offset


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.shadow = role=='shadow'


@contextmanager
def setup():
    with (prior.setup(),patch.object(scene.clocks,'AGES',scene.AGES),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers,Calibration=Memory)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
