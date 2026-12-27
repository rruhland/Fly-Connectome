"""CL1728. Use CL1724's visual estimate to inform the next Ready."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import numpy as np

from . import adaptive_level as roster, adaptive_level_score as score, resting_grip, resting_pitch
from .adaptive_level import base, train, curves

ROOT = Path('artifacts/cl1728_grip_control')
MODES = dict(prior=0, grip=1, wrong=-1)
_replay = None


def path(g, mode):
    return ROOT/f'{mode}-{g}.json.gz'


def inputs():
    return [*roster.inputs(), ROOT/'PROTOCOL.md', Path(__file__), Path(resting_grip.__file__),
            Path(resting_pitch.__file__), Path(resting_pitch.fall_vertical.__file__)]


@contextmanager
def reissue(rows):
    global _replay
    assert _replay is None
    _replay = iter(rows)
    try:
        yield
        assert next(_replay, None) is None
    finally:
        _replay = None


def correction(previous, proposal):
    return min(1.5, max(-1.5, min(previous+.8, max(previous-.8, proposal))))


@contextmanager
def condition(g, mode, receipts, log=None):
    with roster.config(), base.condition(g, 'prior', receipts, log) as sim:
        learner = resting_grip.Grip()
        offers = [(key, (side, 172600+g), hand, offset)
                  for key, (side, _), hand, offset in sim.play.offers(g)]
        episode = sim.play.episode
        actor = sim.play.sim.motor
        offer = actor.offer
        shift = 0.

        class Calibrated(sim.play.Calibration):
            def read(self, x):
                nonlocal shift
                cue = super().read(x)
                old = cue['estimate']
                delta = learner.before_ready(old)-old
                shift = correction(shift, MODES[mode]*delta)
                return dict(cue, estimate=old+shift, shift=shift, previous=old,
                            support=len(learner.measurements))

        @contextmanager
        def wrap(*args):
            seen = []

            def collect(*a, **kw):
                out = offer(*a, **kw)
                seen.append(out['detections'])
                return out

            with episode(*args) as data, patch.object(actor, 'offer', collect):
                yield data
            views, = seen
            setup = data[0]
            if _replay is not None:
                # Regeneration omits the side still. Release this public
                # measurement only after all decisions in the drop.
                saved = next(_replay)
                assert json.loads(json.dumps(views, allow_nan=False)) == saved['detections']
                side = saved['leveling']
            else:
                side = setup['leveling']
            level = dict(angle=side['angle'], raw=side['raw'])
            learner.finish(views, level, setup['prefix']['prep'][-1]['encoder'][1:4])

        with patch.multiple(sim.play, Calibration=Calibrated, episode=wrap,
                            offers=lambda _: offers, path=lambda k: path(k, mode)):
            yield sim


def audit(rows, mode):
    signals = []
    shift = 0.
    for r in rows:
        c = r['cue']
        assert c['support'] == len(signals)
        goal = MODES[mode]*(median(signals)-c['previous']) if signals else 0.
        shift = float(np.clip(np.clip(goal, shift-.8, shift+.8), -1.5, 1.5))
        np.testing.assert_allclose([c['shift'], c['estimate']-c['previous']], shift, rtol=0, atol=1e-12)
        parts = [v for segment, radius in resting_pitch.flights(r['detections'])
                 if (v := resting_pitch.component(segment, radius, False))]
        side = r['leveling']
        if parts and side['raw']:
            x, y = np.sum(parts, axis=0)
            pitch = sum(r['prefix']['prep'][-1]['encoder'][1:4])
            signals.append(side['raw']['angle']-side['angle']+math.degrees(math.atan2(x, y))-pitch)
    return dict(observed=signals)


if __name__ == '__main__':
    driver = sys.modules[__name__]
    if len(sys.argv) == 3:
        train.generate(int(sys.argv[1]), sys.argv[2], driver)
    elif len(sys.argv) == 2:
        score.block(int(sys.argv[1]), driver)
    else:
        score.finalize(driver)
