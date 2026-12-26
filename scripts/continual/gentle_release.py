"""CL1467. Intervene only at release, leaving tangential dynamics intact."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import renew_motion as base

ROOT = Path('artifacts/cl1467_gentle_release')
ORIGINAL = base.original.launch


def launch(seed):
    drift,spin = ORIGINAL(seed)
    return drift,np.zeros_like(spin)


@contextmanager
def setting():
    with patch.object(base.original,'launch',launch),patch.object(base,'ROOT',ROOT):
        yield


if __name__=='__main__':
    with setting():
        base.generate(int(sys.argv[1]))
