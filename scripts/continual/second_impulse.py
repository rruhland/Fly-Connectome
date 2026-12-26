"""CL1469. Use the change in velocity after the first rebound for the next setup."""
from contextlib import contextmanager
from pathlib import Path
import math
import sys
from unittest.mock import patch

from . import gentle_release as prior
from .gentle_release import base

ROOT = Path('artifacts/cl1469_second_impulse')
FAMILIES = ('spin','still')


def change(marks):
    arcs = []
    falling = False
    for m in marks:
        if m is None:
            continue
        if m['vz']<-.28:
            falling = True
        if m['vz']>.28 and falling:
            if len(arcs)==2:
                break
            arcs.append([])
            falling = False
        if arcs and (not arcs[-1] or m['t']-arcs[-1][0][0]<=.125):
            arcs[-1].append((m['t'],m['y']))
    if len(arcs)!=2:
        return
    def slope(arc):
        t = sum(a for a,_ in arc)/len(arc)
        return sum((a-t)*b for a,b in arc)/sum((a-t)**2 for a,_ in arc)
    for arc in arcs:
        if arc[-1][0]-arc[0][0]<.060 or any(not 0<b[0]-a[0]<=.085 for a,b in zip(arc,arc[1:])):
            return
    return slope(arcs[1])-slope(arcs[0])


class Calibration:
    def __init__(self):
        self.total = 0.
        self.count = 1

    def read(self):
        return self.total/self.count

    def learn(self,marks):
        v = change(marks)
        if v is not None and math.isfinite(v):
            sample = .5*(self.read()+math.degrees(v/3))
            self.total += min(2.5,max(-2.5,sample))
            self.count += 1


@contextmanager
def setting(family):
    assert family in FAMILIES
    launch = prior.launch if family=='still' else prior.ORIGINAL
    original = base.condition
    @contextmanager
    def condition(panel,mode):
        with original(panel,mode) as run:
            old = run.setup
            @contextmanager
            def setup(g):
                with old(g):
                    memory = Calibration()
                    class Player(run.play.Calibration):
                        def read(self,x):
                            initial = super().read(x)
                            return dict(initial,estimate=initial['estimate']+memory.read())
                    offer = run.play.sim.motor.offer
                    def trial(*args,**kwargs):
                        out = offer(*args,**kwargs)
                        memory.learn(m for t in out['trace'] if t['started'] and not t['stopped']
                                     for m in t['obs']['samples'])
                        return out
                    with (patch.object(run.play,'Calibration',Player),
                          patch.object(run.play.sim.motor,'offer',trial)):
                        yield
            with patch.object(run,'setup',setup):
                yield run
    with (patch.object(base.original,'launch',launch),
          patch.multiple(base,ROOT=ROOT/family,condition=condition)):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setting(FAMILIES[slot//8]):
        base.generate(slot%8)
