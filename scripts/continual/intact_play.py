"""CL1787. Complete both actions with the mobile cameras and original side detections."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import gap_cost as job
from .gap_cost import SIM, IDS, study, prior, trial, old

ROOT = Path('artifacts/cl1787_intact_play')
original = study.config


@contextmanager
def clean(mode):
    base = job.ROOT if mode=='prior' else ROOT
    with patch.dict(SIM.MISSING,one=()),patch.object(study,'ROOT',base),original(mode):
        yield


def inputs():
    return [*job.inputs(),Path(__file__),ROOT/'PROTOCOL.md']


def generate(start):
    pins = old.src.pins(inputs())
    for i in range(start,start+4):
        assert i in IDS
        with clean('active'):
            trial.generate(i,'active',pins)


if __name__=='__main__':
    generate(int(sys.argv[1]))
