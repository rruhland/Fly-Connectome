"""CL1341. Remove prior flight knowledge only from the preparation estimate."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import changing_arm as long, short_follow as short
from .changing_arm import play,ROLES

ROOT = Path('artifacts/cl1341_drift_memory')
MODULES = (long,short)


@contextmanager
def comparison(module):
    directory = ROOT/('long' if module is long else 'short')
    original = module.setup
    @contextmanager
    def setup(g):
        with original(g):
            class Memory(play.Calibration):
                def read(self,x):
                    with patch.object(self,'role','anchor'):
                        return super().read(x)
            with patch.object(play,'Calibration',Memory):
                yield
    with patch.multiple(module,setup=setup,ROOT=directory,MODE='initial'):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    module = MODULES[slot//4]
    with comparison(module):
        module.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with module.setup(slot%4):
            play.generate(slot%4)
