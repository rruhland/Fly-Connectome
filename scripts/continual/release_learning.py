"""CL1502. Independent changes to release style and rebound within each setup."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from resource import getrusage, RUSAGE_CHILDREN
from time import process_time
from unittest.mock import patch

import numpy as np

ROOT = Path('artifacts/cl1502_release_learning')
FIRST = 150201
HEIGHTS = np.random.default_rng(150200).integers(211, 259, size=(4, 9)).tolist()
OFFERS = (0, 1, 2, 3, 4, 8)
MODES = ('online', 'frozen')
LEVEL = (.62, .84)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def cpu():
    child = getrusage(RUSAGE_CHILDREN)
    return process_time() + child.ru_utime + child.ru_stime


def style(g, j):
    if j == 8:
        return 'held'
    return 'spinning' if bool(g % 2) ^ (j in (1, 2)) else 'gentle'


def level(g, j):
    return None if j == 8 else LEVEL[(g in (0, 3)) ^ (j in (2, 3))]


def launch(seed):
    """Physics only. Velocity is in m/s and angular velocity in rad/s."""
    g, j = divmod(seed - FIRST, 9)
    assert 0 <= g < 4
    rng = np.random.default_rng(1502000 + seed)
    sign = -1 if g < 2 else 1
    if style(g, j) == 'spinning':
        drift, spin, width = rng.uniform(.045, .103), rng.uniform(12., 35.), 4.
    else:
        drift, spin, width = rng.uniform(.010, .045), rng.uniform(0., 6.), 1.
    return sign * drift, np.r_[sign * spin, rng.uniform(-width, width, 2)]


def path(g, mode):
    return ROOT / f'{mode}-{g}.json.gz'


@contextmanager
def condition(g, mode):
    from . import renew_motion as base
    assert mode in MODES and g in range(4)
    angles = tuple((a, a) for a, _ in base.original.ANGLES)
    with (patch.multiple(base.original, FIRST=FIRST, HEIGHTS=HEIGHTS, ANGLES=angles,
                         level=level, launch=launch),
          patch.dict(base.PANELS, release=LEVEL),
          base.condition('release', 'vision' if mode == 'online' else 'frozen') as run,
          run.setup(g)):
        original = list(run.play.offers(g))
        selected = [original[j] for j in OFFERS]
        for j, ((key, material, angle, index), *_) in zip(OFFERS, selected, strict=True):
            assert index == j and key['seed'] == FIRST + 9*g + j
            assert material == level(g, j) and angle == angles[g][0]
        with (patch.object(run.play, 'offers', lambda k: selected),
              patch.object(run.play, 'path', lambda k: path(g, mode))):
            yield run


def generate(g):
    files = [Path(__file__), ROOT / 'PROTOCOL.md']
    for mode in MODES:
        target = path(g, mode)
        assert not target.exists()
        with condition(g, mode) as run:
            run.play.generate(g)
        files.append(target)
        print(mode, g, cpu(), flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}
    with (ROOT / f'cost-{g}.json').open('x') as f:
        json.dump(dict(cpu=cpu(), pins=pins), f)
        f.write('\n')


if __name__ == '__main__':
    import sys
    generate(int(sys.argv[1]))
