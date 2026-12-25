"""CL1013. Intervene once at each fresh retrieval with the same CL1011 procedure."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import recalled_lesson as old, variable_setup as source

ROOT = Path('artifacts/cl1013_repeat_lesson')


@contextmanager
def study():
    with patch.object(old,'ROOT',ROOT),patch.multiple(old.source,ROOT=source.ROOT,offers=source.offers):
        yield


if __name__=='__main__':
    with study():
        old.generate(int(sys.argv[1]))
