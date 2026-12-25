"""CL1027. Use measured camera age on approach only."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import session_clock as run

ROOT = Path('artifacts/cl1027_opening_clock')


@contextmanager
def variant():
    with patch.object(run,'ROOT',ROOT),patch.object(run.play,'SCRIPT','opening_clock'):
        yield


if __name__=='__main__':
    with variant(),run.study():
        run.play.generate(int(sys.argv[1]))
