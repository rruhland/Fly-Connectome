"""CL1835. Measure descent from two visible endpoints around an interruption."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import size_blackout as double
from .size_blackout import one,audit,trial,old

ROOT = Path('artifacts/cl1835_descent_span')


def secant(anchor,previous,stamp,now,paired):
    if not paired or anchor is None or previous is None:
        return
    p,y0,z0,v = anchor
    t,y,z = previous
    if not (v<-.15 and stamp==t and .085<t-p<=.115 and now>=t and now-1/30-p<=.12000001):
        return
    vy,vz = (y-y0)/(t-p),(z-z0)/(t-p)
    if abs(y-y0)<.033 and vz<-.15 and vy**2+vz**2<=16.:
        return dict(y=y,z=z,vy=vy,vz=vz)


def position(self,view,wrist,now,active):
    t,b,f = view['stamp'],view['ball'],view['face']
    if not hasattr(self,'ready_pair'):
        self.ready_pair = self.resume = self.history = None
    before = self.history
    seen = getattr(self,'width',None)
    was = bool(seen and seen.seen)
    skip = bool(seen and seen.skip)
    old = self.resume
    self.resume = None
    v = double.position(self,view,wrist,now,active)
    if not was and self.width.seen:
        self.ready_pair = before
    if skip:
        self.resume,self.ready_pair = self.ready_pair,None
    if active and not v and old:
        v = secant(old,self.previous,t,now,audit.paired_position.paired(t,b,f,wrist,now))
        if v:
            self.anchor = self.previous
            v.update(released=self.released)
    self.history = (*self.previous,v['vz']) if v else None
    return v


@contextmanager
def config(panel,i):
    root = ROOT/panel/str(i//24)
    with (one.config(panel,i),patch.object(trial,'ROOT',root),patch.object(old,'ROOT',root)):
        yield


def inputs():
    return [Path(__file__),ROOT/'PROTOCOL.md',*double.inputs()]


if __name__=='__main__':
    pins = old.src.pins(inputs())
    for panel,i in double.roster()[slice(*map(int,sys.argv[1:]))]:
        with config(panel,i),patch.object(audit.measured_gap.Gap,'position',position):
            j = one.key(panel,i)
            trial.ROOT.mkdir(parents=True,exist_ok=True)
            if not (trial.ROOT/f'cost-active-{j}.json').exists():
                trial.generate(j,'active',pins)
