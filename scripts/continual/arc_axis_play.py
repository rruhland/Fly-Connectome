"""CL1130. Feed previous visual calibration into the direct joint controller."""
from contextlib import contextmanager
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

from . import changed_ball as old, arc_axis as view
from .changed_ball import play,desk,offers

ROOT = Path('artifacts/cl1130_arc_axis')
ROLES = ('arc','once')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(old.Memory):
    def __init__(self,role,g):
        super().__init__('recall',old.old.restore(old.SOURCES[g],'local'))
        self.axis = view.fit.Axis()
        self.freeze = role=='once'
        self.curve = view.prior()


class Capture:
    def __init__(self,trial):
        self.held = []
        self.begin = None
        self.trial = trial

    def observe(self,mark):
        gate,ball,face = mark['gate'],mark['ball'],mark['face']
        if self.begin is None:
            if not gate['verified']:
                if len(self.held)<5:
                    if ball and face:
                        self.held.append(ball[2])
                    else:
                        self.held.clear()
                return
            self.begin = gate['read']
        if len(self.held)<5 or median(self.held)<=0:
            return
        gap = dx = None
        if ball and face:
            radius = median(self.held)
            gap,dx = (face[1]-ball[1])/radius,(ball[0]-face[0])/radius
        self.trial.observe(view.track.Mark(1000*(gate['stamp']-self.begin),1000*(gate['read']-self.begin),gap,dx))


@contextmanager
def episode(engine,g,item,last,learner):
    camera = play.sim.motor.shaft_view
    from dataclasses import replace
    history = learner.axis
    previous = history.slope if history.n else None
    trials = []
    class Side(camera.Shaft):
        def __init__(self):
            super().__init__()
            trial = view.Flight(replace(history),learner.curve)
            trials.append(trial)
            self.capture = Capture(trial)

        def observe(self,mark,packet):
            super().observe(mark,packet)
            self.capture.observe(mark)

        def read(self,now):
            if previous is not None and self.slope is not None:
                self.slope = -previous
            return super().read(now)

    with patch.object(camera,'Shaft',Side),old.episode(engine,g,item,last,learner) as result:
        result[0].update(axis_prior=previous)
        yield result
    assert trials and all(t.axis==trials[0].axis for t in trials)
    if not (learner.freeze and history.n):
        learner.axis = trials[0].axis


@contextmanager
def setup(g):
    with old.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=lambda role:Memory(role,g),
                                      episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
