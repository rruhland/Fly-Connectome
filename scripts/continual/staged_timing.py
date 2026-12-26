"""CL1479. Matched starts and staged adjustments under crossed delays."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import motion_onset as onset
from .motion_onset import bench,stream,timed

ROOT = Path('artifacts/cl1479_staged_timing')
MODES = ('local','fixed','reflect','retain')
OFFSET = 14
SCHEDULE = ((2,1),(2,3),(1,3),(1,1),(2,1),(2,3),(2,3),(2,1),(1,3),(1,1))


class Player(onset.Player):
    def cue(self,h,sign):
        self.opening = True
        if self.rule in ('fixed','reflect'):
            self.fit = onset.Onset()
            self.lag = 0
        super().cue(h,sign)
        self.opening = False

    def delay(self):
        if self.opening:
            return self.age+(self.lag if self.rule=='retain' else 0)
        return self.age+dict(fixed=2,reflect=4-self.lag).get(self.rule,self.lag)


def run(slot):
    old = bench.run
    def launch(i,controller,files):
        old(i,controller,(*files,Path(__file__)))
    with (patch.object(bench,'run',launch),
          patch.multiple(onset,MODES=MODES,ROOT=ROOT,Player=Player),
          patch.multiple(stream,OFFSET=OFFSET,SCHEDULE=SCHEDULE)):
        onset.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
