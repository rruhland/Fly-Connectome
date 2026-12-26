"""CL1410. Vary spin and release drift independently of grip and one another."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import next_flight as motor
from .next_flight import fresh
from .local_pitch import player

ROOT = Path('artifacts/cl1410_free_drop')
MODES = ('flight','vision')


def launch(seed):
    rng = np.random.default_rng(1410000+seed)
    drift,spin = rng.choice([-1,1],2)
    return drift*rng.uniform(.031,.098),np.r_[spin*rng.uniform(16.,34.),rng.uniform(-5.,5.,2)]


@contextmanager
def condition(name):
    assert name in MODES
    @contextmanager
    def setup(g):
        with motor.setup(g):
            class Memory(player.play.Calibration):
                def read(self,x):
                    if name=='vision':
                        with patch.object(self,'role','anchor'):
                            return super().read(x)
                    return super().read(x)
            with patch.object(player.play,'Calibration',Memory):
                yield

    with (patch.object(fresh,'launch',launch),motor.setting('fresh','local') as run,
          patch.multiple(run,ROOT=ROOT/name,setup=setup)):
        yield run


if __name__=='__main__':
    slot = int(sys.argv[1])
    g = slot%4
    with condition(MODES[slot//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
