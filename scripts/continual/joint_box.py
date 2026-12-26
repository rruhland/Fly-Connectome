"""CL1133. Bounded simultaneous pitch movement under CL1128 changes."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import changed_ball as old
from .changed_ball import play,desk,SOURCES,NOISE

ROOT = Path('artifacts/cl1133_joint_box')
ROLES = ('recall','shared')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with old.setup(g),patch.multiple(play,ROOT=ROOT,SCRIPT='joint_box',ROLES=ROLES):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
