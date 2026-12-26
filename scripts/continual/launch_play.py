"""CL1180. Compare measured and stationary openings at the same image age."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import frame_age as panel
from .frame_age import play,desk

ROOT = Path('artifacts/cl1180_launch_play')
ROLES = ('launch','clock','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__(role)
        # All arms use opening drive. The header selects the velocity term.
        self.drive = role!='clock'


@contextmanager
def setup(g):
    with panel.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='launch_play',Calibration=Memory):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
