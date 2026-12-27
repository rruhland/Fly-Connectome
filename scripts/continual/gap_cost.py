"""CL1786. Preserve one genuine side-camera detection on CL1784 releases."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import travel_play as study, travel_play_score as prior
from .travel_play import trial, old

ROOT = Path('artifacts/cl1786_gap_cost')
IDS = [*range(4,8),*range(12,16),*range(20,24)]
SIM = old.audit.baseline.sim


@contextmanager
def clean():
    assert SIM.MISSING['one']==(0,)
    with patch.dict(SIM.MISSING,one=()),patch.object(study,'ROOT',ROOT),study.config('prior'):
        yield


def inputs():
    return [*study.inputs(),Path(__file__),Path(SIM.__file__),Path(prior.__file__),ROOT/'PROTOCOL.md']


def generate(start):
    files = inputs()
    pins = old.src.pins(files)
    for i in range(start,start+4):
        assert i in IDS
        with clean():
            trial.generate(i,'prior',pins)


if __name__=='__main__':
    generate(int(sys.argv[1]))
