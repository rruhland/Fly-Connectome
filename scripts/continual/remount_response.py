"""CL1749. Factorized memory on a changing gripped object."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import posture_play as trial, grip_control as absolute, grip_pivot
from .posture_play import setup

ROOT = Path('artifacts/cl1749_remount_response')
FIRST = 174901
ANGLES = ((2.45, -3.20), (-3.45, 2.55), (-2.15, 3.40), (3.15, -2.75))
HEIGHTS = np.random.default_rng(174900).integers(210, 263, (4, 9)).tolist()
AGE = (.020, .011, .017, .004)
MODES = ('prior', 'adapt', 'absolute', 'once', 'learn')


def angle(g, j):
    return ANGLES[g][int(j in (2, 3))]


def curves(g):
    # Independent actuators built with CL1726's plant family and other draws.
    rng = np.random.default_rng(1749500+g)
    pair = []
    for i in range(2):
        slow = i == g//2
        w = rng.uniform(*((.64, 1.) if slow else (1.35, 1.94)), (3, 1))
        lag = rng.uniform(*((.85, 1.40) if slow else (0., .51)), (3, 1))
        z = rng.uniform(.53, .91, (3, 1))
        t = w*np.maximum(0., np.arange(1, 10)-lag)
        k = np.sqrt(1-z*z)
        y = 1-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)
        y[:, -1] = 1.
        pair.append(y.tolist())
    if g in (0, 3):
        pair[1] = pair[0]
    return pair


def placement(g):
    rng = np.random.default_rng(1749100+g)
    return rng.uniform(-.006, .006), rng.uniform(-.006, .006), rng.uniform(-2., 2.)


def launch(seed):
    g, j = divmod(seed-FIRST, 9)
    rng = np.random.default_rng(1749000+seed)
    sign = (-1)**(j+g//2+j//2)
    return rng.uniform(-.055, .055), np.r_[sign*rng.uniform(3., 11.), rng.uniform(-3., 3., 2)]


def remount(g, item):
    (key, level, old, j), (side, _), (camera, y, z, pitch), offset = item
    assert old == angle(g, 0) and key['seed'] == FIRST+9*g+j
    a = angle(g, j)
    shift = lambda v: np.array(grip_pivot.displacement(v-offset, .099))
    dy, dz = shift(a)-shift(old)
    return ((key, level, a, j), (side, 174900+g), (camera, y+dy, z+dz, pitch), offset)


@contextmanager
def config():
    with patch.multiple(setup, curves=curves, FIRST=FIRST, ANGLES=ANGLES, HEIGHTS=HEIGHTS,
                        AGE=AGE, placement=placement, launch=launch), setup.config():
        yield


class Driver(trial.Driver):
    __file__ = __file__
    MODES = MODES
    recorded = ()

    def __init__(self):
        self.base = sys.modules[__name__]
        self.ROOT = ROOT
        self.curves = curves
        self.saved = None

    def inputs(self):
        return [*setup.inputs(), Path(__file__), ROOT/'PROTOCOL.md',
                *(Path(m.__file__) for m in (absolute, absolute.resting_grip, grip_pivot, trial,
                                            trial.model, trial.model.resting_pitch))]

    @contextmanager
    def condition(self, g, mode, receipts, log=None):
        assert mode in MODES
        learn = mode in ('once', 'learn')
        if mode == 'absolute':
            original = absolute.condition(g, 'grip', receipts, log)
        else:
            original = setup.condition(g, 'prior' if learn else mode, receipts, log)
        with (config(), original as sim, self.install(sim, g, mode) if learn else nullcontext()):
            offers = [remount(g, item) for item in sim.play.offers(g)]
            replay = self.saved is not None and mode == 'absolute'
            with (absolute.reissue(self.saved) if replay else nullcontext(),
                  patch.multiple(sim.play, offers=lambda _: offers, path=lambda _: self.path(g, mode))):
                yield sim


if __name__ == '__main__':
    setup.train.generate(int(sys.argv[1]), sys.argv[2], Driver())
