"""CL1177. Direct conditional joint response at the first available deadline."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import soft_mount as panel
from .soft_mount import play,desk

ROOT = Path('artifacts/cl1177_opening_drive')
ROLES = ('drive','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with panel.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='opening_drive'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
