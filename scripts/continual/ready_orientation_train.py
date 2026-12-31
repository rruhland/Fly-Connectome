"""CL1994. Training sensor perturbation only, never expose true tilt to a policy."""
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from .ready_orientation import SIGMA, MISSING


@lru_cache(maxsize=1)
def practice():
    path = Path(__file__).resolve().parents[2]/"artifacts/cl1994_ready_orientation/practice.json.gz"
    rows = json.loads(gzip.decompress(path.read_bytes()))["rows"]
    assert len(rows)==160
    error = np.array([r["tilt"]-r["true"] for r in rows])
    present = np.array([r["present"] for r in rows])
    return error,present


def draw(rng, tilt):
    """Return vectorized tilt, conditional sigma and presence as in estimate.

    Radians. Fixed/changed no-roll families mixed equally. For an installation
    shared between simulated offers, reuse the same draw over that group.
    """
    tilt = np.asarray(tilt,dtype=float)
    error,present = practice()
    idx = rng.integers(len(error),size=tilt.shape)
    mask = present[idx]
    return (np.where(mask,tilt+error[idx],0.), np.where(mask,SIGMA,MISSING.sigma), mask)
