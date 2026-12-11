"""Initialize the TT43 per-search coverage recorder when calling its trial method directly."""
import sys
from unittest.mock import patch

from . import tt623_label_fidelity as T


def run(part):
    original = T.mentor.worker
    def worker(*args):
        original(*args)
        coach = T.mentor.TEACHER
        trial = coach.trial
        def record(*args,**kwargs):
            coach.in_rank = False
            coach.metrics = {}
            coach.decision_tick = coach.engine.tick
            return trial(*args,**kwargs)
        coach.trial = record
    with patch.object(T.mentor,"worker",worker):
        T.run(part)


if __name__=="__main__":
    run(int(sys.argv[1]))
