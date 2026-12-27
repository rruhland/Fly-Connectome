"""CL1649. Measure a short secant through a single missed detection."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import flicker_play as sim
from .flicker_play import fit, job, cap, pair
from .flexible_desk import Vision

ROOT = Path('artifacts/cl1649_measured_gap')


class Gap(Vision):
    def __init__(self):
        super().__init__()
        self.anchor = None
        self.gaps = 0
        self.events = []

    def position(self,view,wrist,now,active):
        t = view['stamp']
        if t>now or wrist and wrist['stamp']>now:
            raise ValueError('Undelivered camera observation')
        hand = wrist['ball'] if wrist and now-wrist['stamp']<=.068 else None
        normal = super().observe(view,hand)
        if normal:
            self.anchor = self.previous
            self.gaps = 0
            return normal
        if not view['ball']:
            self.gaps += 1
            return None
        old = self.anchor
        one = self.gaps==1
        self.anchor = None
        self.gaps = 0
        if (not active or not one or not old or self.previous is None
                or not pair.paired(t,view['ball'],view['face'],wrist,now)):
            return None
        _,y,z = self.previous
        t0,y0,z0 = old
        dt = t-t0
        if not .040<=dt<=.085 or now-1/30-t0>.12000001:
            return None
        vy,vz = (y-y0)/dt,(z-z0)/dt
        if vy*vy+vz*vz>16.:
            return None
        self.anchor = self.previous
        self.events.append(dict(t=t,at=now,prior=t0,vy=vy,vz=vz))
        return dict(y=y,z=z,vy=vy,vz=vz,released=self.released)


@contextmanager
def install(play,build=Gap):
    stream = play.job.pair.stream

    @contextmanager
    def wrap(engine):
        active = False
        pending = []
        with stream(engine) as step:
            class Images(play.sim.play.Images):
                def read(self,now,*args,**kwargs):
                    for r,w in super().read(now,*args,**kwargs):
                        pending.append((now,w))
                        yield r,w

            class Optics(build):
                def observe(self,row,hand):
                    now,w = pending.pop(0)
                    return self.position(row,w,now,active)

            def act(header,packet):
                nonlocal active
                assert not pending
                result = step(header,packet)
                active = bool(result.get('choice'))
                return result
            with patch.object(play.sim.play,'Images',Images),patch.object(play.sim.play.desk,'Vision',Optics):
                yield act
        assert not pending
    with patch.object(play.job.pair,'stream',wrap):
        yield


def path(g):
    return ROOT/f'gap-{g}.json.gz'


@contextmanager
def condition(g,mode,receipts,log=None):
    assert mode=='gap'
    with sim.condition(g,'cap',receipts,log) as src:
        with install(src.play),patch.object(src.play,'path',path):
            yield src


def generate(g):
    assert not path(g).exists()
    receipts,log = [],[]
    files = [ROOT/'PROTOCOL.md',Path(__file__),job.JS,cap.JS,job.law.response.PRIOR,
             sim.path(g,'cap'),*(Path(m.__file__) for m in
             (job,job.host,job.camera,job.base,cap,pair,sim,sys.modules[Vision.__module__]))]
    with condition(g,'gap',receipts,log) as src:
        src.play.generate(g)
        assert len(receipts)==len(log)==len(job.OFFERS)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files+[path(g)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    generate(int(sys.argv[1]))
