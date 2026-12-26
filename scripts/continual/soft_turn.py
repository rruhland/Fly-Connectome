"""CL1310. Pitch acceleration constraint on the short feedback player."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import sliding_switch as prior
from .sliding_switch import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROOT = Path('artifacts/cl1310_soft_turn')
ROLES = ('online','constant')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='soft_turn'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
