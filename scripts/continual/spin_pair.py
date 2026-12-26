"""CL1491. Repeat the same transfer with just the initial x spin reversed."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import same_handle as original
from .same_handle import table,base,wrist,cpu,SOURCE,estimates,geometry,desk_angle

ROOT = Path('artifacts/cl1491_spin_pair')
MODES = ('vision','table','reverse')
LAUNCH = base.original.launch


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


def launch(seed):
    drift,spin = LAUNCH(seed)
    delta = spin.copy()
    delta[0] *= -1.
    return drift,delta


def run(g):
    with (patch.object(base.original,'launch',launch),
          patch.multiple(original,ROOT=ROOT,MODES=MODES)):
        original.run(g)


if __name__=='__main__':
    run(int(sys.argv[1]))
