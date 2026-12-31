"""Independent CL2100 witness with diagnostic cuts and resumable per-game keys.

This is an alternative to the minimal CL2098 verify. It retains native cut
points for future counterfactual diagnosis, as in CL2077 and CL2095. Both
witness routes use the full stock physics and distinct serve reconstruction.
"""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

from . import rally_random100 as player
from .rally_random100 import ROLES,N,ROOT,base,match,proof,job,pressure
from .rally_continuation95 import witness,update

PLAN=ROOT/"PROTOCOL.md"
study=player.declared()
DECK=study.manifest


@contextmanager
def court(role):
    with study.court(role) as x,patch.object(proof,"DECK",DECK):
        yield x


class Partial(Exception):
    pass


def warm(role,n):
    if not 0<n<N:
        raise ValueError("prefix only")
    original=proof.witness.verify
    def prefix(paths,deck,unused):
        with TemporaryDirectory() as d:
            original(paths[:n],deck,Path(d)/"discard.json")
        raise Partial
    with patch.object(proof.witness,"verify",prefix):
        try:
            witness.verify(role,sys.modules[__name__])
        except Partial:
            return
        raise AssertionError("partial history was accepted as complete")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if len(sys.argv)==3:
        warm(sys.argv[1],int(sys.argv[2]))
    else:
        witness.verify(sys.argv[1],sys.modules[__name__])
