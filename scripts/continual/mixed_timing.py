"""CL1737. Fresh histories with a second actuator mode, independently rendered."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import coupled_timing as pilot
from .coupled_timing import setup, base

ROOT = Path('artifacts/cl1737_timing_transfer')
MODES = (*pilot.MODES, 'start')
FIRST = 173701
HEIGHTS = np.random.default_rng(173700).integers(205, 266, (4, 9)).tolist()
ANGLES = tuple((x, x) for x in (2.30, -3.10, 3.55, -1.55))
AGE = (.008, .018, .012, .022)


def curves(g):
    """Joint-dependent overshoot superposed on the main response, same final gain."""
    rng = np.random.default_rng(1737500+g)
    pair = []

    def response(speed, delay, damping):
        w, lag, z = [rng.uniform(*span, (3, 1)) for span in (speed, delay, damping)]
        t = w*np.maximum(0., np.arange(1, 10)-lag)
        k = np.sqrt(1-z*z)
        return 1-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)

    for i in range(2):
        slow = i == g//2
        main = response((.67, 1.) if slow else (1.38, 2.05),
                        (.95, 1.55) if slow else (0., .40), (.58, .90))
        other = response((1.05, 2.45), (.25, 1.6), (.28, .52))
        gain = rng.uniform(.15, .30, (3, 1))
        y = main+gain*(other-main)
        y[:, -1] = 1.
        pair.append(y.tolist())
    return pair


def placement(g):
    rng = np.random.default_rng(1737100+g)
    return rng.uniform(-.007, .007), rng.uniform(-.007, .007), rng.uniform(-3., 3.)


def launch(seed):
    rng = np.random.default_rng(1737000+seed)
    return rng.uniform(-.060, .060), np.r_[rng.uniform(-12., 12.), rng.uniform(-4., 4., 2)]


def path(g, mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def config():
    with patch.multiple(setup, curves=curves, ANGLES=ANGLES, AGE=AGE, FIRST=FIRST,
                        HEIGHTS=HEIGHTS, placement=placement, launch=launch), setup.config():
        yield


@contextmanager
def condition(g, mode, receipts, log=None):
    assert mode in MODES
    raw = pilot.signal
    initial = []

    def startup(row, constants):
        if not initial:
            initial.append(raw(row, constants))
        return initial[0]

    driver = setup if mode in ('prior', 'adapt') else pilot
    role = 'both' if mode == 'start' else mode
    with (config(), patch.object(pilot, 'signal', startup if mode == 'start' else raw),
          driver.condition(g, role, receipts, log) as sim):
        offers = [(key, (side, 173700+g), hand, offset)
                  for key, (side, _), hand, offset in sim.play.offers(g)]
        with patch.multiple(sim.play, offers=lambda _: offers, path=lambda _: path(g, mode)):
            yield sim


def inputs():
    return [*pilot.inputs(), ROOT/'PROTOCOL.md', Path(__file__), Path(pilot.__file__)]


if __name__ == '__main__':
    setup.train.generate(int(sys.argv[1]), sys.argv[2], sys.modules[__name__])
