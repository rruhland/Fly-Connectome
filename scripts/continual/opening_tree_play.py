"""CL1678. New wrist poses, spin, exposure age, material switches and returns."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import buffered_camera as clock, opening_tree as fit
from .buffered_camera import roster, gap, actor, carrier, src, run
from .opening_tree import ROOT

FIRST = 167801
ANGLES = tuple((x,x) for x in (-3.15,2.85,2.70,-2.65))
HEIGHTS = np.random.default_rng(167800).integers(211,259,(4,9)).tolist()
AGE = (.010,.025,.015,-.005)
JS = Path(__file__).with_name('opening_tree.cjs')
MODES = ('carrier','span','tree','fixed','reset')


def launch(seed):
    g = (seed-FIRST)//9
    rng = np.random.default_rng(1678000+seed)
    v,w = (.075,23.) if g%2 else (.050,6.)
    return rng.uniform(-v,v),np.r_[rng.uniform(-w,w),rng.uniform(-3.,3.,2)]


def level(g,j):
    return None if j==8 else (.78,.62)[(g in (1,2))^(j in (2,3))]


def placement(g):
    rng = np.random.default_rng(1678100+g)
    return rng.uniform(-.006,.006),rng.uniform(-.006,.006),rng.uniform(-2.5,2.5)


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def config():
    with patch.multiple(roster,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,launch=launch,
                        level=level,placement=placement):
        yield


@contextmanager
def condition(g,mode,receipts,log=None):
    role = 'flex' if mode in ('span','tree') else mode
    with config(),roster.condition(g,role,receipts,log) as sim:
        class Older(gap.job.host.Images):
            def __init__(self,rig,sensor,seed,model):
                older = replace(sensor,age=sensor.age+AGE[g])
                super().__init__(rig,older,seed,model)
                assert len(self.streams)==2 and all(t.sensor==older for t in self.streams)
        script = carrier.JS if mode=='carrier' else clock.JS if mode=='span' else JS
        offers = [(key,(side,167800+g),hand,offset) for key,(side,_),hand,offset in sim.play.offers(g)]
        with (patch.object(gap.job.host,'Images',Older),
              patch.multiple(sim.play,SCRIPT=script.stem,offers=lambda _:offers,path=lambda k:path(k,mode))):
            yield sim


def generate(g,mode):
    assert mode in MODES and not path(g,mode).exists()
    files = [Path(__file__),JS,clock.JS,actor.JS,carrier.JS,gap.job.JS,gap.cap.JS,run.BASE,
             clock.fit.BASE,clock.fit.ROOT/'fit.json.gz',gap.job.law.response.PRIOR,
             ROOT/'PROTOCOL.md',ROOT/'ACTIVE.md',ROOT/'fit.json',
             *(Path(m.__file__) for m in (gap,gap.job,gap.sim,gap.gap,carrier,actor,roster,
                                          gap.job.base,gap.job.host,gap.job.camera))]
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as sim:
        files.extend(Path(m.__file__) for m in (sim.play,sim.play.job.run))
        sim.play.generate(g)
        assert len(receipts)==len(log)==len(gap.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=gap.job.base.cpu(),pins=src.pins(files+[path(g,mode)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,gap.job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
