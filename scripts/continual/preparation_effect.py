"""CL1725. Interventions on the wrist estimate in coupled development simulations."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import plant_switch as base

ROOT = Path('artifacts/cl1725_preparation_effect')
OFFSETS = dict(positive=1.2, negative=-1.2)


def path(g, mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def condition(g, mode, receipts, log=None):
    with base.condition(g, 'prior', receipts, log) as sim:
        class Calibrated(sim.play.Calibration):
            def read(self, x):
                cue = super().read(x)
                return dict(cue, estimate=cue['estimate']+OFFSETS[mode], shift=OFFSETS[mode])

        with patch.multiple(sim.play, Calibration=Calibrated, path=lambda k: path(k, mode)):
            yield sim


def inputs():
    return [*base.sources(), ROOT/'PROTOCOL.md', Path(__file__),
            Path(__file__).with_name('wrist_start.py'),
            ROOT.parent/'cl1417_wrist_prior/results.json']


def generate(g, mode, driver):
    assert not driver.path(g, mode).exists()
    files = driver.inputs()
    receipts, log = [], []
    with driver.condition(g, mode, receipts, log) as sim:
        files.extend(Path(m.__file__) for m in (sim.play, sim.play.job.run))
        sim.play.generate(g)
        assert len(receipts) == len(log) == len(base.gap.OFFERS)
    with (driver.ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=base.gap.job.base.cpu(), pins=base.src.pins(files+[driver.path(g, mode)]),
                  curves=driver.curves(g), receipts=receipts, log=log), f, allow_nan=False)
        f.write('\n')
    print(g, mode, base.gap.job.base.cpu(), flush=True)


curves = base.curves


if __name__ == '__main__':
    generate(int(sys.argv[1]), sys.argv[2], sys.modules[__name__])
