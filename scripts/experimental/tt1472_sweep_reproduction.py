"""Reproduce TT1451 games and witness in distinct Python processes."""
from unittest.mock import patch
import sys
from . import tt1451_sweep_games as T
from .tt4_transfer_trial import _read


def games(role,slot):
    with (patch.object(T.H.H,'S',T.O.S),patch.multiple(T.H,ROOT=T.ROOT,PLAN=T.PLAN,
            INDICES=_read(T.PLAN)['indices'],Select=T.Select)):
        T.H.run(role,slot)


if __name__=='__main__':
    games(*sys.argv[1:])
