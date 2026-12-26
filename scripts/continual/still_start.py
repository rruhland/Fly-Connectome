"""CL1416. Start from stationary observations without moving the bare arm."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import fixed_handle as source

ROOT = Path('artifacts/cl1416_still_start')
MODES = ('posterior','vision')


def idle():
    # The first receipt creates the continuous actuator, at its rest target.
    return np.zeros((1,5)),[]


def zero(views,q,method):
    assert views is None and not q
    return dict(estimate=0.)


@contextmanager
def condition(name):
    with source.condition(name) as run:
        original = run.setup
        @contextmanager
        def setup(g):
            with original(g):
                class Passive(run.play.Calibration):
                    def __init__(self,role):
                        super().__init__(role)
                        self.calibration = zero
                        self.age = self.start_age = 40
                        self.wrist = 50
                with (patch.object(run.camera_carry,'calibration',idle),
                      patch.object(run.play,'Calibration',Passive)):
                    yield
        with patch.multiple(run,ROOT=ROOT/name,setup=setup):
            yield run


if __name__=='__main__':
    slot = int(sys.argv[1])
    g = slot%4
    with condition(MODES[slot//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
