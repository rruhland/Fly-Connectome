"""CL1478. Measure position onset once per cue, avoiding the braking transient."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import queue_change as stream
from .queue_change import bench,timed

ROOT = Path('artifacts/cl1478_motion_onset')
MODES = ('unchanged','diagnostic','local','retain')


class Onset:
    def __init__(self):
        self.count = self.shift = 0
        self.clear()

    def clear(self):
        self.remaining = 0

    def begin(self,q,ref):
        self.q = np.rint(q[:5]/timed.UNIT)
        self.start = ref.copy()
        self.remaining = 4

    def observe(self,ref,q):
        if self.remaining:
            if self.remaining==4:
                u = (ref-self.start)/timed.UNIT
                size = np.linalg.norm(u)
                if size<4:
                    self.clear()
                    return self.shift
                self.direction = u/size
                self.minimum = max(3.,.35*size)
            moved = np.rint(q/timed.UNIT)-self.q
            if moved@self.direction>=self.minimum:
                self.shift = 4-self.remaining
                self.count += 1
                self.clear()
            else:
                self.remaining -= 1
        return self.shift


class Player(timed.Player):
    def __init__(self,role,earlier,bank):
        super().__init__(role,earlier,bank)
        self.fit = Onset()

    def cue(self,h,sign):
        if self.rule=='local':
            self.fit = Onset()
            self.lag = 0
        self.fit.begin(h['q'],self.latest)
        super().cue(h,sign)

    def delay(self):
        if self.rule=='unchanged':
            return 0
        if self.rule=='diagnostic':
            return self.age+self.supplied
        return self.age+self.lag


class Rally(stream.Rally):
    def __init__(self,role,earlier,bank):
        self.player = Player(role,earlier,bank)
        self.schedules = iter(stream.SCHEDULE)
        self.channel = bench.Delivery(0,0)

    def on_read(self,t,stamp,accepted,q,applied):
        if self.player.rule=='diagnostic':
            self.player.supplied = self.channel.actuation
        super().on_read(t,stamp,accepted,q,applied)


def run(slot):
    old = bench.run
    def launch(i,controller,files):
        old(i,controller,(*files,Path(__file__)))
    with (patch.object(timed,'MODES',MODES),patch.object(bench,'run',launch),
          patch.multiple(stream,ROOT=ROOT,Rally=Rally)):
        stream.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
