"""CL282. New held-out compact camera offsets, same physical starting states."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import ground_views as capture
from .ground_views import digest,_read,_write

ROOT = Path('artifacts/cl282_wrist_edge')


def schedule(ids,training):
    assert not training
    assert len(ids)==len(set(ids))==40
    return np.random.default_rng(2820).uniform(-1.,1.,(len(ids),4))*[5.,5.,10.,.006]


def run(slot):
    with patch.multiple(capture,ROOT=ROOT,schedule=schedule):
        capture.run('test',slot)
    path = ROOT/f'test-{slot}.json'
    d = _read(path)
    f = Path(__file__)
    d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    _write(path,d)


if __name__=='__main__':
    run(int(sys.argv[1]))
