"""CL948. Alter requested acceleration with the same CL902 online motor."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import drop_memory as base

ROOT = Path('artifacts/cl948_impact_slope')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('negative', 'flat', 'positive')
original = base.prior.cases


def cases(g, files):
    files.update((Path(__file__), Path(base.__file__), SCRIPT.with_name('face_policy.cjs'),
                  SCRIPT.with_name('face_response.cjs'), Path('artifacts/cl758_table_tool/prior.json')))
    yield from original(g, files)


@contextmanager
def player(g, role, memory):
    # No archive goes to the learner. Keep the CL941 per-drop fit for audit.
    with patch.dict(os.environ, CL948_ROLE=role, CL902_LAG=str(g%2)), base.sim.play.engine('impact_slope') as engine:
        yield engine


@contextmanager
def experiment():
    with patch.multiple(base, ROOT=ROOT, SCRIPT=SCRIPT, ROLES=ROLES, player=player), \
            patch.object(base.prior, 'cases', cases):
        yield


if __name__ == '__main__':
    with experiment():
        base.run(sys.argv[1])
