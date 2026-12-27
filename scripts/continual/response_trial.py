"""CL1693. Fresh coupled play for response-dependent late effort."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import opening_replication as old, response_drive as fit
from .opening_replication import active,src
from .opening_tree_play import gap,actor,carrier,run,roster

ROOT = Path('artifacts/cl1693_response_trial')
JS = Path(__file__).with_suffix('.cjs')
FIRST = 169301
HEIGHTS = np.random.default_rng(169300).integers(210,261,(4,9)).tolist()
ANGLES = tuple((x,x) for x in (-2.9,3.1,-3.4,2.6))
AGE = (.005,.015,-.005,.020)
MODES = ('signed','erase','size','reverse','fixed','reset')


def level(g,j):
    band = (.62,.78) if g<2 else (.60,.80)
    return None if j==8 else band[(g in (0,3))^(j in (2,3))]


def placement(g):
    rng = np.random.default_rng(1693100+g)
    return rng.uniform(-.006,.006),rng.uniform(-.006,.006),rng.uniform(-2.5,2.5)


def launch(seed):
    rng = np.random.default_rng(1693000+seed)
    v,w = (.055,9.) if (seed-FIRST)//9<2 else (.070,19.)
    return rng.uniform(-v,v),np.r_[rng.uniform(-w,w),rng.uniform(-3.,3.,2)]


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
    with (config(),patch.dict(os.environ,CL1693=mode),
          active.condition(g,role,receipts,log) as sim):
        offers = [(key,(side,169300+g),hand,offset)
                  for key,(side,_),hand,offset in sim.play.offers(g)]
        with patch.multiple(sim.play,offers=lambda _:offers,path=lambda k:path(k,mode)):
            yield sim


def generate(g,mode):
    assert mode in MODES and not path(g,mode).exists()
    files = [Path(__file__),ROOT/'PROTOCOL.md',ROOT/'ACTIVE.md',JS,old.actor.JS,actor.JS,
             carrier.JS,gap.job.JS,gap.cap.JS,run.BASE,actor.ROOT/'fit.json.gz',fit.fit.FIT,
             fit.ROOT/'signed.json',fit.ROOT/'size.json',fit.ROOT/'screen.json.gz',
             gap.job.law.response.PRIOR,*(Path(m.__file__) for m in
             (active,fit,gap,gap.job,gap.sim,gap.gap,carrier,actor,roster,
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
