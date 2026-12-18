"""CL553. Reuse orthogonal directions across both practice rosters."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import paired_policy as prior

ROOT = Path('artifacts/cl553_shared_direction')
N = 8


def directions(*_):
    raw = np.random.default_rng(553).normal(size=(prior.D,N))
    q,r = np.linalg.qr(raw)
    return (q*np.sign(np.diag(r))).T*np.sqrt(prior.D)


def run(slot):
    with patch.multiple(prior,perturb=directions,ROOT=ROOT):
        prior.train(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
