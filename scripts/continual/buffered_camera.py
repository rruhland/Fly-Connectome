"""CL1676. Change camera exposure age without changing host activity."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import gentle_return as roster, contact_span as fit
from .gentle_return import actor, carrier, gap, run, src

ROOT = Path('artifacts/cl1676_buffered_camera')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('carrier','flex','span','reset','fixed')
NORMAL = ('prior','old','nominal')
CACHED = dict(prior='carrier',old='flex')


def path(g,mode):
    if mode in CACHED:
        return roster.path(g,CACHED[mode])
    return ROOT/f'{mode}-{g}.json.gz'


def age(mode):
    if mode not in MODES+NORMAL:
        raise ValueError('Unregistered age')
    return .020 if mode in MODES else 0.


@contextmanager
def condition(g,mode,receipts,log=None):
    extra = age(mode)
    original = CACHED.get(mode,mode)
    new = original not in ('carrier','flex')
    role = 'flex' if original in ('span','nominal') else original
    with roster.condition(g,role,receipts,log) as sim:
        class Older(gap.job.host.Images):
            def __init__(self,rig,sensor,seed,model):
                older = replace(sensor,age=sensor.age+extra)
                super().__init__(rig,older,seed,model)
                assert len(self.streams)==2 and all(t.sensor==older for t in self.streams)
        script = JS.stem if new else sim.play.SCRIPT
        with (patch.object(gap.job.host,'Images',Older),
              patch.multiple(sim.play,SCRIPT=script,path=lambda k:path(k,mode))):
            yield sim


def check_clock(receipts,baseline,extra):
    for a,b in zip(receipts,baseline,strict=True):
        # Camera batches stop with visibility. Motion can change their count.
        t0,d0,x0,y0 = b[0]
        for t,d,x,y in a:
            assert x<=y<=t
            assert abs((t+d-x)-(t0+d0-x0)-extra)<1.e-10
            assert abs((t+d-y)-(t0+d0-y0)-extra)<1.e-10
        assert all(p[:2]==q[:2] for p,q in zip(a,b))


def generate(g,mode):
    assert mode in MODES+('nominal',) and not path(g,mode).exists()
    clock = roster.ROOT/f'cost-flex-{g}.json'
    files = [Path(__file__),JS,actor.JS,carrier.JS,gap.job.JS,gap.cap.JS,run.BASE,fit.BASE,
             fit.ROOT/'fit.json.gz',gap.job.law.response.PRIOR,ROOT/'PROTOCOL.md',clock,
             *(Path(m.__file__) for m in (gap,gap.job,gap.sim,gap.gap,carrier,actor,roster,
                                          gap.job.base,gap.job.host,gap.job.camera))]
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as sim:
        files.extend(Path(m.__file__) for m in (sim.play,sim.play.job.run))
        sim.play.generate(g)
        assert len(receipts)==len(log)==len(gap.OFFERS)
    check_clock(receipts,json.loads(clock.read_bytes())['receipts'],age(mode))
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=gap.job.base.cpu(),pins=src.pins(files+[path(g,mode)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,gap.job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
