"""CL110. Replay direct commands with isolated opponent and collision checks."""
import sys
from unittest.mock import patch
from . import live_windup as live,reach_audit as cap,ready_trace as replay


def run(slot,role):
    sys.setrecursionlimit(5000)
    with cap.scene(0,slot),patch.object(replay.rd,'ROOT',live.folder(slot,role).parent):
        replay.capture('prepared')


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
