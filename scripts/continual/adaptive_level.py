"""CL1726. Update the next simulated Ready correction from public arcs."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import preparation_effect as train, preparation_arc as arc
from .preparation_effect import base

ROOT = Path('artifacts/cl1726_adaptive_level')
FIT = train.ROOT/'results.json'
MODES = dict(prior=0, adapt=1, reverse=-1)
FIRST = 172601
HEIGHTS = np.random.default_rng(172600).integers(210, 261, (4, 9)).tolist()
ANGLES = tuple((v, v) for v in (-2.95, 3.25, -.65, 2.80))
AGE = (.015, .005, .020, .010)


def gain():
    fit = json.loads(FIT.read_bytes())
    assert fit['advance']
    return fit['gain'][0]['overall']


class Level:
    """The inferred correction is expressed in the original wrist estimate's frame."""
    def __init__(self, mode):
        self.rate = gain()
        self.direction = MODES[mode]
        self.total = self.shift = 0.
        self.n = 0

    def update(self, speed):
        if speed is not None:
            self.n += 1
            self.total += float(np.clip(self.shift-speed/self.rate, -2., 2.))
            goal = self.direction*self.total/(1+self.n)
            self.shift = float(np.clip(self.shift+np.clip(goal-self.shift, -.8, .8), -1.5, 1.5))


def curves(g):
    rng = np.random.default_rng(1726500+g)
    pair = []
    for i in range(2):
        slow = i == g//2
        w = rng.uniform(.67, 1., (3, 1)) if slow else rng.uniform(1.38, 2.05, (3, 1))
        lag = rng.uniform(.95, 1.55, (3, 1)) if slow else rng.uniform(0., .4, (3, 1))
        z = rng.uniform(.58, .9, (3, 1))
        t = w*np.maximum(0., np.arange(1, 10)-lag)
        k = np.sqrt(1-z*z)
        y = 1-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)
        y[:, -1] = 1.
        pair.append(y.tolist())
    return pair


def placement(g):
    rng = np.random.default_rng(1726100+g)
    return rng.uniform(-.006, .006), rng.uniform(-.006, .006), rng.uniform(-2.5, 2.5)


def launch(seed):
    rng = np.random.default_rng(1726000+seed)
    return rng.uniform(-.055, .055), np.r_[rng.uniform(-10., 10.), rng.uniform(-3., 3., 2)]


def path(g, mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def config():
    with patch.multiple(base, curves=curves, ANGLES=ANGLES, AGE=AGE, FIRST=FIRST,
                        HEIGHTS=HEIGHTS, placement=placement, launch=launch):
        yield


@contextmanager
def condition(g, mode, receipts, log=None):
    with config(), base.condition(g, 'prior', receipts, log) as sim:
        learner = Level(mode)
        offers = [(key, (side, 172600+g), hand, offset)
                  for key, (side, _), hand, offset in sim.play.offers(g)]
        episode = sim.play.episode

        class Calibrated(sim.play.Calibration):
            def read(self, x):
                cue = super().read(x)
                return dict(cue, estimate=cue['estimate']+learner.shift,
                            shift=learner.shift, previous=cue['estimate'], support=learner.n)

        @contextmanager
        def wrap(engine, *args):
            samples = []

            def send(header, packet):
                if packet is not None:
                    obs = packet.get('obs', packet)
                    samples.extend(obs['samples'])
                return engine(header, packet)

            with episode(send, *args) as data:
                yield data
            learner.update(arc.observe(samples)[0])

        with patch.multiple(sim.play, Calibration=Calibrated, episode=wrap, offers=lambda _: offers,
                            path=lambda k: path(k, mode)):
            yield sim


def inputs():
    return [*train.inputs(), ROOT/'PROTOCOL.md', Path(__file__), Path(arc.__file__), FIT]


if __name__ == '__main__':
    train.generate(int(sys.argv[1]), sys.argv[2], sys.modules[__name__])
