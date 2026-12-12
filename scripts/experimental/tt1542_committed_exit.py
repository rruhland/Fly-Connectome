"""Finish all ten committed controls when the archived point stopped early."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt1541_exit_memory as G
from .tt4_transfer_trial import _read,_write,_hash
ROOT = Path('artifacts/tt1542_committed_exit')
PLAN = ROOT/'protocol.json'
original = G.packets


def packets(m,r):
    d,n,p = original(m,r)
    if p and n<14:
        assert n>4
        np.testing.assert_allclose(d[4:n],p['drive'][:n-4],rtol=0,atol=1.e-9)
        d[4:14] = p['drive']
        n = 14
    return d,n,p


def design():
    ROOT.mkdir()
    p = _read(G.PLAN)
    for f in (G.PLAN,Path(__file__)):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))]=_hash(f)
    p.update(repair='TT1541 stopped on the drive equality check before analysis. '
        'An archive may end before the committed ten controls expire. Verify '
        'the full recorded part and complete from the public +10 gesture on '
        'all roles. No outcome-dependent truncation. Retain checks, criteria and data.')
    _write(PLAN,p)


def run(slot):
    with patch.multiple(G,PLAN=PLAN,ROOT=ROOT,packets=packets):
        G.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
