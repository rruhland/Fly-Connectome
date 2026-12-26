"""CL1167. Preserve a full movement increment after returning to a learned mount."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import short_margin as panel
from .short_margin import play,desk

ROOT = Path('artifacts/cl1167_mount_reserve')
ROLES = ('grip','last')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__('wide')
        self.release = role=='last'

    def shift(self):
        if self.release and self.incoming:
            return self.incoming[-1]/self.slope
        return 0.


@contextmanager
def setup(g):
    with panel.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='mount_reserve'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
