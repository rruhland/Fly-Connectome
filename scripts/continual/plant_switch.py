"""CL1709. Different transient shapes at fixed static gain in coupled play."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import ready_position_trial as prev
from .ready_position_trial import active,src,gap,actor,carrier,run,roster

ROOT = Path('artifacts/cl1709_plant_switch')
JS = Path(__file__).with_suffix('.cjs')
FIRST = 170901
HEIGHTS = np.random.default_rng(170900).integers(210,261,(4,9)).tolist()
ANGLES = tuple((x,x) for x in (-3.,3.35,.3,-2.65))
AGE = (.010,.020,.005,.015)
MODES = ('prior','reset','fixed')


def curves(g):
    """Fixed end gain. Half the histories start slower, half faster."""
    rng = np.random.default_rng(1709500+g)
    pair = []
    for i in range(2):
        slow = i==(g//2)
        w = rng.uniform(.67,1.,(3,1)) if slow else rng.uniform(1.38,2.05,(3,1))
        lag = rng.uniform(.95,1.55,(3,1)) if slow else rng.uniform(0.,.40,(3,1))
        z = rng.uniform(.58,.9,(3,1))
        t = w*np.maximum(0.,np.arange(1,10)-lag)
        k = np.sqrt(1-z*z)
        y = 1-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)
        y[:,-1] = 1.
        pair.append(y.tolist())
    return pair


def level(g,j):
    return None if j==8 else (.62,.78)[(g+j)%2]


def placement(g):
    rng = np.random.default_rng(1709100+g)
    return rng.uniform(-.006,.006),rng.uniform(-.006,.006),rng.uniform(-2.5,2.5)


def launch(seed):
    rng = np.random.default_rng(1709000+seed)
    return rng.uniform(-.055,.055),np.r_[rng.uniform(-10.,10.),rng.uniform(-3.,3.,2)]


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def config():
    with patch.multiple(active,JS=JS,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,
                        AGE=AGE,placement=placement,level=level,launch=launch):
        yield


@contextmanager
def condition(g,mode,receipts,log=None):
    assert mode in MODES
    role = mode if mode in ('fixed','reset') else 'tree'
    with config(),patch.dict(os.environ,CL1709_PLANT=json.dumps(curves(g))),active.condition(g,role,receipts,log) as sim:
        offers = [(key,(side,170900+g),hand,offset)
                  for key,(side,_),hand,offset in sim.play.offers(g)]
        with patch.multiple(sim.play,offers=lambda _:offers,path=lambda k:path(k,mode)):
            yield sim


def sources():
    return [Path(__file__),ROOT/'PROTOCOL.md',JS,prev.JS.with_name('lag_probe.cjs'),
            prev.JS.with_name('recall_plant.cjs'),prev.JS.with_name('recorded_motion.cjs'),
            prev.JS.with_name('position_response.cjs'),prev.JS.with_name('shared_opening.cjs'),
            ROOT.parent/'cl1680_shared_opening/fit.json',ROOT.parent/'cl696_desk_response/results.json',
            actor.JS,carrier.JS,gap.job.JS,gap.cap.JS,run.BASE,actor.ROOT/'fit.json.gz',
            gap.job.law.response.PRIOR,*(Path(m.__file__) for m in
             (prev,active,gap,gap.job,gap.sim,gap.gap,carrier,actor,roster,
              gap.job.base,gap.job.host,gap.job.camera))]


def generate(g,mode):
    assert mode in MODES and not path(g,mode).exists()
    files = sources()
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as sim:
        files.extend(Path(m.__file__) for m in (sim.play,sim.play.job.run))
        sim.play.generate(g)
        assert len(receipts)==len(log)==len(gap.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=gap.job.base.cpu(),pins=src.pins(files+[path(g,mode)]),
                  curves=curves(g),receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,gap.job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
