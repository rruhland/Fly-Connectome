"""CL1987. Run a locked preparation while retaining CL1986 observations and scoring."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import rival_random as job, rival_random_witness as witness
from . import rally_handover_live as held

ROOT=Path("artifacts/cl1987_rival_settle")
PLAN=ROOT/"PROTOCOL.md"
NAME="settle"


def models(files,m):
    files.update({PLAN,Path(__file__),held.settle.PLAN})
    return held.library(files,"settle",combined=m)


def inputs(role):
    assert role==NAME
    return [ROOT/f"{role}-{i}.json.gz" for i in range(24)], ROOT/f"{role}.json",ROOT/f"cuts-{role}.npz"


@contextmanager
def protocol():
    roster=job.roster
    def setup():
        deck,practice,m,locked=roster()
        files=set(map(Path,locked))
        model=models(files,m)
        return deck,practice,model,job.pins(files)
    with (patch.multiple(job,path=lambda role,i:inputs(role)[0][i],ROLES=(NAME,),controller=lambda _:held.Controller,roster=setup),
          patch.object(witness,"inputs",inputs)):
        yield


def cases(files):
    return witness.examples(*inputs(NAME),files)


def play():
    for role in job.ROLES:
        assert all(job.path(role,i).is_file() for i in range(24))
    with protocol():
        job.run(NAME)


if __name__=="__main__":
    sys.setrecursionlimit(7500)
    if sys.argv[1]=="play":
        play()
    elif sys.argv[1]=="replay":
        ps,out,cuts=inputs(NAME)
        witness.archive(ps,job.DECK,out,cuts)
    else:
        raise ValueError(sys.argv)
