"""CL1346. CL1345 feedback weights on the fixed-grip release challenge."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import hand_release as run, drop_practice as train

ROOT = Path('artifacts/cl1346_weak_opening')


@contextmanager
def study():
    with (patch.object(run,'ROOT',ROOT),patch.object(run.prior.prior,'MODEL',train.MODEL)):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with study(),run.variant(run.MODES[slot//4]) as install:
        run.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with install(slot%4):
            run.play.generate(slot%4)
