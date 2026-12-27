"""CL1668. New gentle launches, mount angles, camera placements and responses."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import motor_recourse_play as actor, as_placed
from .motor_recourse_play import gap, carrier, src, run

ROOT = Path('artifacts/cl1668_gentle_return')
FIRST = 166801
HEIGHTS = np.random.default_rng(166800).integers(211,259,(4,9)).tolist()
ANGLES = ((-2.75,)*2,(2.35,)*2,(3.8,)*2,(-2.1,)*2)
MODES = ('carrier','flex','reset','fixed')


def style(g,j):
    return 'hold' if j==8 else ('one' if (g+j)%2 else 'normal')


def launch(seed):
    rng = np.random.default_rng(1668000+seed)
    return rng.uniform(-.045,.045),np.r_[rng.uniform(-5.,5.),rng.uniform(-2.,2.,2)]


def level(g,j):
    return None if j==8 else (.62 if j in (2,3) else .78)


def placement(g):
    rng = np.random.default_rng(1668100+g)
    return rng.uniform(-.006,.006),rng.uniform(-.006,.006),rng.uniform(-2.5,2.5)


def alternate(g):
    return bool(g%2)


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def config():
    with (patch.object(as_placed,'ANGLES',ANGLES),
          patch.multiple(gap,FIRST=FIRST,HEIGHTS=HEIGHTS,style=style,launch=launch,level=level,
                         clock=gap.sim.clock,alternate=alternate,placement=placement)):
        yield


@contextmanager
def condition(g,mode,receipts,log=None):
    with config(),actor.condition(g,mode,receipts,log) as sim:
        offers = [(key,(side,166800+g),hand,offset) for key,(side,_),hand,offset in sim.play.offers(g)]
        assert all(k[2]==ANGLES[g][0] for k,*_ in offers)
        with patch.multiple(sim.play,offers=lambda _:offers,path=lambda k:path(k,mode)):
            yield sim


def generate(g,mode):
    assert mode in MODES and not path(g,mode).exists()
    files = [Path(__file__),actor.JS,carrier.JS,gap.job.JS,gap.cap.JS,run.BASE,
             actor.ROOT/'fit.json.gz',gap.job.law.response.PRIOR,ROOT/'PROTOCOL.md',
             *(Path(m.__file__) for m in (gap,gap.job,gap.sim,gap.gap,gap.pair,carrier,actor,as_placed))]
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as sim:
        files.extend(Path(m.__file__) for m in (sim.play,sim.play.job.run,gap.job.base,gap.job.host))
        sim.play.generate(g)
        assert len(receipts)==len(log)==len(gap.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=gap.job.base.cpu(),pins=src.pins(files+[path(g,mode)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,gap.job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
