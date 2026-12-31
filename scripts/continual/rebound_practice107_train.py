"""Acquire direct joint control across varied installations with the same ES."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import face_lesson96_train as earlier, rebound_practice107_bank as fast
from .rebound_practice107_bank import W,ROOT,PLAN,bank,rig,delivery,motion
from .face_lesson96_train import motor

SEED=2107100
EPOCHS=400
FIT=ROOT/"acquired.npz"
CHECK=ROOT/"checks.json"


def sources():
    return fast.sources()|{Path(__file__),Path(motor.__file__),Path(earlier.__file__),
              Path(bank.es.__file__)}


def observe(rows):
    gate=motion.Turn()
    previous=0.
    live=False
    for row in rows:
        active,fresh,h,v,_,_,_,stamp=row[:8]
        if fresh and not live:
            live=gate.read(stamp,h,v,stamp-previous)
        previous=stamp
        if active:
            if not live:
                raise AssertionError("public turn missing")
            return True
        if live:
            raise AssertionError("activation withheld")
    return False


@contextmanager
def acquisition():
    standard=earlier.motions
    def check(rows,*args):
        observe(rows)
        return standard(rows,*args)
    with patch.multiple(earlier,fast=fast,ROOT=ROOT,PLAN=PLAN,SEED=SEED,EPOCHS=EPOCHS,
                FIT=FIT,CHECK=CHECK,sources=sources,motions=check):
        yield


if __name__=="__main__":
    with acquisition():
        {"verify":earlier.verify,"fit":earlier.train}[sys.argv[1]]()
