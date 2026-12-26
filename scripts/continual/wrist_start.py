"""CL1418. Replace the startup probe with an estimate learned from prior setups."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import still_start as passive, wrist_prior as fit
from .still_start import MODES

ROOT = Path('artifacts/cl1418_wrist_start')
MODEL = fit.ROOT/'results.json'


@contextmanager
def condition(name):
    policy = json.loads(MODEL.read_text())
    assert policy['gate']
    model = policy['models'][-1]
    with passive.condition(name) as run:
        original = run.setup
        @contextmanager
        def setup(g):
            with original(g):
                class Memory(run.play.Calibration):
                    def read(self,x):
                        if self.initial is None:
                            value = fit.estimate(model,x['wrist'])
                            def initial(views,q,method):
                                assert views is None and not q
                                return dict(estimate=value)
                            self.calibration = initial
                        return super().read(x)
                with patch.object(run.play,'Calibration',Memory):
                    yield
        with patch.multiple(run,ROOT=ROOT/name,setup=setup):
            yield run


if __name__=='__main__':
    slot = int(sys.argv[1])
    g = slot%4
    with condition(MODES[slot//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
