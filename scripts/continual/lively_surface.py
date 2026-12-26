"""CL1434. Paired change to simulated rebound with no controller intervention."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import as_placed as base

ROOT = Path('artifacts/cl1434_lively_surface')
LEVEL = (.760,.840)
MODES = ('vision','frozen')


@contextmanager
def condition():
    with patch.multiple(base,ROOT=ROOT,LEVEL=LEVEL,MODES=MODES):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    g = slot%4
    with condition(),base.condition(MODES[slot//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
