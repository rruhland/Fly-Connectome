"""CL1161. Learn directional persistence separately from typical speed."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import drop_switch as switch
from .drop_switch import previous,play,desk

ROOT = Path('artifacts/cl1161_release_direction')
ROLES = ('direction','latest')
PANELS = (previous,switch)


def path(slot):
    return ROOT/f'part-{slot}.json.gz'


class Direction:
    def __init__(self):
        self.sign = 0
        self.balance = self.count = 0
        self.speed = 0.

    def predict(self):
        return self.sign*self.speed*self.balance/(self.count+1)

    def learn(self,incoming):
        if incoming is None or incoming==0.:
            return
        last = self.sign
        self.sign = 1 if incoming>0 else -1
        self.balance += last*self.sign
        self.count += 1
        self.speed += (abs(incoming)-self.speed)/self.count


class Memory(previous.Memory):
    def __init__(self,role):
        super().__init__('both')
        self.latest = role=='latest'
        self.direction = Direction()

    def update(self,x,cue,lesson,origin):
        super().update(x,cue,lesson,origin)
        self.direction.learn(lesson['incoming'])

    def shift(self):
        if self.latest:
            return self.incoming[-1]/self.slope if self.incoming else 0.
        return self.direction.predict()/self.slope


@contextmanager
def setup(slot):
    panel,g = divmod(slot,4)
    with (PANELS[panel].setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,
          Calibration=Memory,path=lambda _:path(slot))):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setup(slot):
        play.generate(slot%4)
