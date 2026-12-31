"""Public reissue before acquiring the extension. No simulator at inference."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import face_lesson96_train as proto,impact_memory121_bank as fast
from .impact_memory121_bank import ROOT,PLAN,W,source,motor,bank,delivery

FIT=ROOT/"acquired.npz"
CHECK=ROOT/"checks.json"
SEED=2121100
EPOCHS=640


class Practice:
    @staticmethod
    def Skill(w,mode):
        return motor.Skill(w,mode,fast.prior()[106:])


def sources():
    return fast.sources()|{Path(__file__),Path(proto.__file__)}


@contextmanager
def acquisition():
    standard=proto.motions
    def check(rows,saved,skill,base):
        source.train.observe(rows)
        return standard(rows,saved,skill,base[:106])
    with patch.multiple(proto,fast=fast,motor=Practice,ROOT=ROOT,PLAN=PLAN,SEED=SEED,
              EPOCHS=EPOCHS,FIT=FIT,CHECK=CHECK,sources=sources,motions=check):
        yield


if __name__=="__main__":
    with acquisition():
        {"verify":proto.verify,"fit":proto.train}[sys.argv[1]]()
