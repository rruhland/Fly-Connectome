"""CL1993. Replicate the locked high and settle movements on new native launches."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import json
import sys

from . import rival_settle as trial, rival_random as job, rival_random_witness as proof

ROOT=Path("artifacts/cl1993_rival_confirm")
RESERVE=ROOT.parent/"tt2435_cl1993_roster"
PLAN=ROOT/"PROTOCOL.md"
DECK=RESERVE/"allocation.json"
LOCK=ROOT/"lock.json"
SEED=32199300
ROLES=("settle","high")


def choose(role):
    return {"settle":lambda a,m:trial.held.Controller(a,m[1]),
            "high":lambda a,m:job.policy.Controller(a,m[0])}[role]


@contextmanager
def fixed():
    load=job.library
    def combined(files):
        files.update([Path(__file__),Path(proof.__file__),Path(trial.__file__)])
        high=load(files)
        return high,trial.models(files,high)
    with (patch.multiple(job,ROOT=ROOT,RESERVE=RESERVE,PLAN=PLAN,DECK=DECK,LOCK=LOCK,SEED=SEED,
                         ROLES=ROLES,library=combined,controller=choose),
          patch.multiple(proof,ROOT=ROOT,DECK=DECK,ROLES=ROLES)):
        yield


def checked():
    deck,practice,models,locked=job.roster()
    data=json.loads(DECK.read_bytes())
    assert data["seed"]==SEED and data["study"]==str(PLAN)
    old=json.loads(Path("artifacts/tt2434_cl1986_roster/allocation.json").read_bytes())
    assert not set(deck["fingerprints"]).intersection(old["deck"]["fingerprints"])
    assert not set(deck["fingerprints"].values()).intersection(old["deck"]["fingerprints"].values())
    assert not any(91000000<=int(i)<=91099999 for i in deck["fingerprints"])
    return deck,practice,models,locked


def run(role):
    with fixed():
        loaded=checked()
        with patch.object(job,"roster",lambda:loaded):
            job.run(role)


def verify(role):
    from scripts.experimental import tt1432_long_cut as long
    # Only this read-only prior (shape and limits) is used by the diagnostic tap.
    with fixed(), patch.object(long.P.T,"motor",lru_cache(1)(long.P.T.motor)):
        paths,out,cuts=proof.inputs(role)
        proof.archive(paths,DECK,out,cuts)


if __name__=="__main__":
    sys.setrecursionlimit(7600)
    arg=sys.argv[1]
    if arg=="allocate":
        with fixed():
            job.allocate()
    elif arg not in ROLES:
        raise ValueError(arg)
    elif len(sys.argv)==2:
        run(arg)
    elif sys.argv[2]=="verify":
        verify(arg)
    else:
        raise ValueError(sys.argv)
