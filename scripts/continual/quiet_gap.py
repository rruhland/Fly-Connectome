"""CL1173. Single-exchange deferral of unrequested reversals."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import remount_play as panel
from .remount_play import play,desk

ROOT = Path('artifacts/cl1173_quiet_gap')
ROLES = ('quiet','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.room = False


@contextmanager
def setup(g):
    with panel.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='quiet_gap'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
