"""CL107. Replay without the learner for each grip, checking all native events."""
import sys
from unittest.mock import patch
from . import live_recovery as job,ready_trace as replay,reach_audit as cap


def run(slot):
    sys.setrecursionlimit(5000)
    with cap.scene(0,slot),patch.object(replay.rd,'ROOT',job.folder(slot).parent):
        replay.capture('prepared')


if __name__=='__main__':
    run(int(sys.argv[1]))
