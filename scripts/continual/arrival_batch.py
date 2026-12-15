"""Run CL225 streams and their replays on distinct cores even within the same slot."""
import os
import sys
from unittest.mock import patch
from . import arrival_games as run

_work = run.worker


def dedicated(panel,slot,role,replay,core):
    cores = sorted(os.sched_getaffinity(0))
    # The inherited harness otherwise assigns the same CPU to both players.
    os.sched_setaffinity(0,{cores[(run.ROLES.index(role)+2*int(replay))%len(cores)]})
    _work(panel,slot,role,replay,next(iter(os.sched_getaffinity(0))))


if __name__=='__main__':
    with patch.object(run,'worker',dedicated):
        run.batch(int(sys.argv[1]))
