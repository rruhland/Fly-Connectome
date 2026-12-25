"""CL1100. Reconstruct native states at each CL1099 cue."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import single_donor as run,history_states as states

ROOT = Path('artifacts/cl1100_donor_cuts')
ROLES = run.ROLES+('informed',)


def paths(slot):
    root = run.ROOT/run.ROLES[slot]
    return root/f'live-{slot}.json.gz',root/f'replay-{slot}.json'


@contextmanager
def context():
    with patch.multiple(states,ROOT=ROOT,paths=paths,STREAMS=[(run,k) for k in run.ROLES]):
        yield


if __name__=='__main__':
    with context(),patch.multiple(states.RECORDER,ROOT=ROOT,points=states.points):
        states.RECORDER.capture(int(sys.argv[1]))
