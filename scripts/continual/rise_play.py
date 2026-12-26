"""CL1299. Online rising evidence in the continuous simulation loop."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import sliding_switch as prior
from .sliding_switch import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROOT = Path('artifacts/cl1299_rise_play')
ROLES = ('online',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='rise_play'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
