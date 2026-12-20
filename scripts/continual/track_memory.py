"""CL672. Disable observation writes or erase memory at visual boundaries."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import context_flight as source
from .context_flight import prior,stream,center,panel,warm,wrist,worker,digest

ROOT = Path('artifacts/cl672_track_memory')
ROLES = ('early','late','erase')
BLOCKS = ('initial',*source.BLOCKS)


def reference(block):
    return (prior.ROOT,'online') if block=='initial' else (source.ROOT/block,'reset')


def condition(i,block):
    return prior.condition(i) if block=='initial' else source.condition(i,block)


class Limited(prior.Motion):
    def __init__(self,weights,mode):
        if mode not in ROLES:
            raise ValueError(mode)
        super().__init__(weights,'online')
        self.mode = mode
        self.breaks = []

    def curve(self,x):
        if len(x)==3:
            self.breaks.append(self.recent[-1][0])
            if self.mode=='erase':
                self.precision,self.rhs = .25,0.
        first = len(self.breaks)==1
        update = self.mode=='erase' or first==(self.mode=='early')
        self.role = 'online' if update else 'static'
        return super().curve(x)


def build(bank,view,role,make,*args):
    step = prior.build(bank,view,'online',make,*args)
    p = step.__self__.player
    p.flight = stream.Clock(Limited(prior.weights(),role),'keep')
    return step


def run(i):
    files = {ROOT/'PROTOCOL.md',panel.SCREEN,prior.DATA,Path(__file__)}
    files.update(Path(m.__file__) for m in (panel,prior,stream,prior.frame,center,prior.prior,prior.prior.trial,
                                           source,prior.prior.trial.panel.job.source))
    warm.drop.prior_map(files)
    bank = warm.warm(files)
    screen = worker._read(panel.SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    rigs = tuple(center.fit.adjusted(r,screen['delta']) for r in panel.RIGS)
    launch = center.scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    with (patch.object(center.start,'Range',prior.prior.trial.camera),patch.object(wrist,'Cameras',stream.Cameras),
          patch.object(center.scatter,'run',left)):
        for block in BLOCKS:
            center.start.run(ROOT/block,i,rigs,lambda k:condition(k,block),ROLES,
                             lambda *a:build(bank,*a),tuple(files))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
