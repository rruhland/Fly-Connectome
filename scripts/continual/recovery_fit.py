"""CL1446. Replace just the renewed readout."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import renew_motion as control

ROOT = Path('artifacts/cl1446_recovery_fit')


@contextmanager
def setting():
    with patch.multiple(control,SCRIPT='recovery_fit',ROOT=ROOT):
        yield


if __name__=='__main__':
    with setting():
        control.generate(int(sys.argv[1]))
