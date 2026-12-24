"""CL947. Use a public leveling history to retrieve a motor response."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import drop_memory as base

ROOT = Path('artifacts/cl947_ready_recall')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('recall', 'pooled', 'local')
original = base.prior.cases


def cases(g, files):
    files.update((Path(__file__), Path(base.__file__)))
    yield from original(g, files)


@contextmanager
def player(g, role, memory):
    with patch.dict(os.environ, CL947_ROLE=role, CL902_LAG=str(g%2),
                    CL947_MEMORY=json.dumps(memory, allow_nan=False)), base.sim.play.engine('level_memory') as engine:
        yield engine


@contextmanager
def experiment():
    with patch.multiple(base, ROOT=ROOT, SCRIPT=SCRIPT, ROLES=ROLES, player=player), \
            patch.object(base.prior, 'cases', cases):
        yield


if __name__ == '__main__':
    with experiment():
        base.run(sys.argv[1])
