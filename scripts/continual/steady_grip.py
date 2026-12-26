"""CL1412. Continual inference of flight persistence for preparation only."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import flight_persistence as memory, free_drop as releases
from .free_drop import motor,player

ROOT = Path('artifacts/cl1412_steady_grip')
PANELS = ('independent','repeat','fresh')


@contextmanager
def condition(name):
    assert name in PANELS
    @contextmanager
    def setup(g):
        with motor.setup(g):
            class Memory(player.play.Calibration):
                def __init__(self,role):
                    super().__init__(role)
                    self.bias = memory.Memory()

                def read(self,x):
                    with patch.object(self,'role','anchor'):
                        cue = super().read(x)
                    self.baseline = cue['estimate']
                    if not self.bias.entries:
                        return cue
                    value,_ = self.bias.read(self.baseline)
                    return dict(estimate=value,source=None,method='posterior')

                def update(self,x,cue,lesson,origin):
                    self.bias.learn(self.baseline,lesson,self.observed,origin)
                    super().update(x,cue,lesson,origin)
            with patch.object(player.play,'Calibration',Memory):
                yield

    control = releases.condition('flight') if name=='independent' else motor.setting(name,'local')
    with control as run,patch.multiple(run,ROOT=ROOT/name,setup=setup):
        yield run


if __name__=='__main__':
    assert json.loads((ROOT.parent/'cl1411_flight_persistence/results.json').read_text())['gate']
    slot = int(sys.argv[1])
    g = slot%4
    with condition(PANELS[slot//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
