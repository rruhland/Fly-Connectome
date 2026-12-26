"""CL1262. Learn the behavior of the continuing controller at optical deadlines."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import edge_play as prior
from .edge_play import play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level

ROOT = Path('artifacts/cl1262_follow_edge')
ROLES = ('adapt','locked','cold')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='follow_edge'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
