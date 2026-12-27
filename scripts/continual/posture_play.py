"""CL1748. Update the meaning of the wrist image on a continuously moving arm."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import posture_evidence as model, mixed_timing as mixed
from .mixed_timing import setup

ROOT = Path('artifacts/cl1748_posture_play')
PANELS = dict(earlier=setup, newer=mixed)


class Driver:
    __file__ = __file__
    MODES = ('prior', 'adapt', 'once', 'learn')
    recorded = ('prior', 'adapt')

    def __init__(self, panel):
        self.ROOT = ROOT/panel
        self.ROOT.mkdir(exist_ok=True)
        self.base = PANELS[panel]
        self.curves = self.base.curves
        self.saved = None

    def path(self, g, mode):
        return self.ROOT/f'{mode}-{g}.json.gz'

    def inputs(self):
        return [*self.base.inputs(), ROOT/'PROTOCOL.md', Path(__file__),
                Path(self.base.__file__), Path(model.__file__), Path(model.resting_pitch.__file__)]

    @contextmanager
    def reissue(self, rows):
        assert self.saved is None
        self.saved = iter(rows)
        try:
            yield
            assert next(self.saved, None) is None
        finally:
            self.saved = None

    @contextmanager
    def condition(self, g, mode, receipts, log=None):
        assert mode in self.MODES
        with self.base.condition(g, 'prior', receipts, log) as sim:
            with self.install(sim, g, mode):
                yield sim

    @contextmanager
    def install(self, sim, g, mode):
        memory = model.Alignment(mode)
        actor = sim.play.sim.motor
        offer, episode = actor.offer, sim.play.episode

        class Calibrated(sim.play.Calibration):
            def read(self, x):
                cue = super().read(x)
                old = cue['estimate']
                result = memory.read(old)
                return dict(cue, previous=old, estimate=old+result['shift'],
                            shift=result['shift'], support=result['support'])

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

        with patch.multiple(sim.play, Calibration=Calibrated, episode=wrap,
                            path=lambda _: self.path(g, mode)):
            yield


if __name__ == '__main__':
    panel, g, mode = sys.argv[1:]
    driver = Driver(panel)
    assert mode not in driver.recorded
    setup.train.generate(int(g), mode, driver)
