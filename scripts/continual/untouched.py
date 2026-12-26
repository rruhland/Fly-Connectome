"""CL1419. Preserve initial camera placement throughout the session."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import wrist_start as learner, frame_play as camera

ROOT = Path('artifacts/cl1419_untouched')


def fixed(*args):
    return dict(guide=dict(degrees=None),applied=0.)


@contextmanager
def condition(mode='vision'):
    assert mode=='vision'
    with (learner.condition(mode) as run,patch.object(camera,'initial',fixed),
          patch.object(run,'ROOT',ROOT/mode)):
        yield run


if __name__=='__main__':
    g = int(sys.argv[1])
    with condition() as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
