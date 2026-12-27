"""CL1900. Move the switch into the strike separately for two joint groups."""
from pathlib import Path
from itertools import product

import numpy as np

ROOT = Path('artifacts/cl1900_drive_stagger')
PROTOCOL = ROOT/'PROTOCOL.md'
LOCK = '4c51f1053fa95f5352db0fd40217edeaca2a1c08a784146223d925005965b951'
OUT = ROOT/'grid.json.gz'
GRID = list(product(range(-5, 6), repeat=2))
ZERO = GRID.index((0, 0))
PREFIX = 10


def shift(tape, elevation, steering):
    """Positive delay repeats earlier travel rates, negative delay skips them."""
    assert tape.shape == (46, 5) and abs(tape).max() <= .8
    delay = [steering, elevation, elevation, elevation, steering]
    out = tape.copy()
    for j, d in enumerate(delay):
        if d:
            at = np.arange(PREFIX, len(out))
            out[at, j] = np.interp(at-d, np.arange(len(tape)), tape[:, j], right=0.)
    return out
