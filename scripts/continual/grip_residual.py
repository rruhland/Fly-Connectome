"""CL1311. Estimate grip visually and remember a separate apparent flight bias."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import soft_turn as prior
from .soft_turn import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROOT = Path('artifacts/cl1311_grip_residual')
ROLES = ('online','geometry')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Residual:
    def __init__(self):
        self.total = 0.
        self.count = 0

    def read(self):
        return self.total/(1+self.count)

    def learn(self,angle,pitch,visual):
        if angle is None or pitch is None or visual is None:
            return
        self.total += angle-pitch-visual
        self.count += 1


@contextmanager
def setup(g):
    with prior.setup(g):
        base = play.Calibration
        class Memory(base):
            def __init__(self,name):
                super().__init__('online')
                self.residual = Residual()
                self.learn_bias = name=='online'

            def read(self,x):
                with patch.object(self,'role','anchor'):
                    cue = super().read(x)
                shift = self.residual.read() if self.learn_bias else 0.
                return dict(cue,visual=cue['estimate'],bias=shift,estimate=cue['estimate']+shift)

            def update(self,x,cue,lesson,origin):
                if self.learn_bias and cue['method']=='relative':
                    self.residual.learn(lesson['adjusted'],self.observed,cue['visual'])
                super().update(x,cue,lesson,origin)

        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
