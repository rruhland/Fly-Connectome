"""Restore the early snapshot after tape verification, before continuing to the cue."""
from unittest.mock import patch
import sys
from . import tt981_fast_teacher as T


def run(slot):
    branch = T.A.O.branch
    def verify(job,state,tape):
        result = branch(job,state,tape)
        T.A.O.load(T.S.M.WORLD[0][0],state)
        return result
    with patch.object(T.A.O,'branch',verify):
        T.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
