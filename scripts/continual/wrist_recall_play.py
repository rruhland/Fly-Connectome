"""CL1779. Camera and racket remount in a fully coupled simulation."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import wrist_recall, remount_response as panel
from .posture_play import model, setup

ROOT = Path("artifacts/cl1779_wrist_recall")
FIRST = 177901
ANGLES = ((2.90, -2.50), (-3.35, 3.15), (-2.45, 3.55))
AGE = (.007, .018, .012)
HEIGHTS = np.random.default_rng(177900).integers(210, 261, (3, 9)).tolist()
MODES = ('prior', 'pool', 'recall', 'delete')
SCALE = ROOT.parent/'cl1417_wrist_prior/results.json'


def scales():
    return tuple(json.loads(SCALE.read_bytes())['models'][-1]['scale'])


def angle(g, j):
    return ANGLES[g][int(j in (2, 3))]


def placement(g):
    rng = np.random.default_rng(1779100+g)
    return tuple(np.r_[rng.uniform(-.006, .006, 2), rng.uniform(-2.5, 2.5)])


def launch(seed):
    rng = np.random.default_rng(1779000+seed)
    return rng.uniform(-.055, .055), np.r_[rng.uniform(-10., 10.), rng.uniform(-3., 3., 2)]


def curves(g):
    rng = np.random.default_rng(1779500+g)
    pair = []
    for i in range(2):
        slow = i == g//2
        w = rng.uniform(*((.67, 1.) if slow else (1.38, 2.05)), (3, 1))
        lag = rng.uniform(*((.95, 1.55) if slow else (0., .4)), (3, 1))
        z = rng.uniform(.58, .9, (3, 1))
        t = w*np.maximum(0., np.arange(1, 10)-lag)
        k = np.sqrt(1-z*z)
        y = 1-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)
        y[:, -1] = 1.
        pair.append(y.tolist())
    return pair


def remount(g, item):
    (key, level, old, j), (side, _), (camera, y, z, pitch), offset = item
    assert key['seed'] == FIRST+9*g+j and old == ANGLES[g][0]
    if j in (2, 3):
        # Preserve the pivot geometry, then move the camera relative to it.
        def arm(a):
            return np.array(panel.grip_pivot.displacement(a-offset, .099))
        dy, dz = arm(angle(g, j))-arm(old)
        a, b, c = placement(g)
        y, z, pitch = y+dy-2*a, z+dz-2*b, pitch-2*c
    return ((key, level, angle(g, j), j), (side, 177900+g), (camera, y, z, pitch), offset)


@contextmanager
def config():
    with patch.multiple(setup, curves=curves, FIRST=FIRST, ANGLES=ANGLES, HEIGHTS=HEIGHTS,
                        AGE=AGE, placement=placement, launch=launch), setup.config():
        yield


class Driver(panel.trial.Driver):
    __file__ = __file__
    MODES = MODES
    recorded = ()

    def __init__(self):
        self.ROOT = ROOT
        self.base = sys.modules[__name__]
        self.saved = None
        self.curves = curves

    def inputs(self):
        return [*setup.inputs(), ROOT/'PROTOCOL.md', Path(__file__), Path(wrist_recall.__file__),
                Path(panel.grip_pivot.__file__), Path(panel.trial.__file__), Path(model.__file__),
                Path(model.resting_pitch.__file__), SCALE]

    @contextmanager
    def condition(self, g, mode, receipts, log=None):
        assert mode in MODES
        with config(), setup.condition(g, 'prior', receipts, log) as sim:
            offers = [remount(g, item) for item in sim.play.offers(g)]
            with (patch.multiple(sim.play, offers=lambda _: offers, path=lambda _: self.path(g, mode)),
                  self.install(sim, mode) if mode != 'prior' else nullcontext()):
                yield sim

    @contextmanager
    def install(self, sim, mode):
        memory = wrist_recall.Calibration(wrist_recall.Associations(scales(), mode))
        actor = sim.play.sim.motor
        offer, episode = actor.offer, sim.play.episode

        class Calibrated(sim.play.Calibration):
            def read(self, x):
                cue = super().read(x)
                return dict(cue, **memory.read(x['wrist'], cue['estimate']))

        @contextmanager
        def wrap(*args):
            stream = []

            def capture(*a, **kwargs):
                result = offer(*a, **kwargs)
                stream.append(result['detections'])
                return result

            with episode(*args) as data, patch.object(actor, 'offer', capture):
                yield data
            views, = stream
            initial = data[0]
            if self.saved is None:
                side = initial['leveling']
            else:
                saved = next(self.saved)
                assert json.loads(json.dumps(views, allow_nan=False)) == saved['detections']
                side = saved['leveling']
            prep = initial['prefix']['prep'][-1]
            memory.update(model.evidence(views, side, prep['issued'][1:4],
                                         prep['encoder'][1:4], initial['cue']['previous']))

        with patch.multiple(sim.play, Calibration=Calibrated, episode=wrap):
            yield


if __name__ == '__main__':
    setup.train.generate(int(sys.argv[1]), sys.argv[2], Driver())
