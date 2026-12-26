"""CL1172. Retain a requested pitch when equal joint contributions are infeasible."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import remount_play as panel
from .remount_play import play,desk

ROOT = Path('artifacts/cl1172_alignment_share')
ROLES = ('share','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with panel.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='alignment_share'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
