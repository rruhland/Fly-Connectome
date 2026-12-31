"""Train through a changing prediction with independent command and grade checks."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import face_lesson96_train as proto,predictive_hand116_bank as fast
from .predictive_hand116_bank import ROOT,PLAN,W,source,motor,bank,delivery

FIT=ROOT/"acquired.npz"
CHECK=ROOT/"checks.json"
SEED=2116100
EPOCHS=400


class Practice:
    @staticmethod
    def Skill(w,mode):
        v=fast.prior()
        return motor.Skill(w,mode,v[106:154],v[154:].reshape(3,15))


def sources():
    return fast.sources()|{Path(__file__),Path(proto.__file__)}


@contextmanager
def acquisition():
    standard=proto.motions
    def check(rows,*args):
        source.train.observe(rows)
        return standard(rows,*args[:-1],args[-1][:106])
    with patch.multiple(proto,fast=fast,motor=Practice,ROOT=ROOT,PLAN=PLAN,SEED=SEED,
              EPOCHS=EPOCHS,FIT=FIT,CHECK=CHECK,sources=sources,motions=check):
        yield


if __name__=="__main__":
    with acquisition():
        {"verify":proto.verify,"fit":proto.train}[sys.argv[1]]()
