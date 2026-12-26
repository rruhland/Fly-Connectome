"""CL1448. Limit renewed pitch changes following a large lateral observation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import renew_motion as control

ROOT = Path('artifacts/cl1448_pitch_coast')


@contextmanager
def setting():
    with patch.multiple(control,SCRIPT='pitch_coast',ROOT=ROOT):
        yield


if __name__=='__main__':
    with setting():
        control.generate(int(sys.argv[1]))
