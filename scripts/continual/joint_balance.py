"""CL986. Preserve all CL985 starts, observations and online roll updates."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import roll_gap as gap

ROOT = Path('artifacts/cl986_joint_balance')
ROLES = ('balanced',)
SCRIPT = 'joint_balance'


def path(g):
    return ROOT/f'part-{g}.json.gz'


if __name__=='__main__':
    with patch.multiple(gap,ROOT=ROOT,ROLES=ROLES,SCRIPT=SCRIPT):
        gap.generate(int(sys.argv[1]))
