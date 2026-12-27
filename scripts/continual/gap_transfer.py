"""CL1652. Carry, freeze or reset the arm model on new interrupted drops."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import measured_gap as gap
from .measured_gap import sim, job, cap, fit, pair

ROOT = Path('artifacts/cl1652_gap_transfer')
FIRST = 165201
HEIGHTS = np.random.default_rng(165200).integers(211,259,(4,9)).tolist()
OFFERS = (0,1,2,3,4,5,8)
MODES = ('base','carry','fixed','reset')
OBSERVER = dict(base='instant',carry='instant',fixed='fixed',reset='reset')


def style(g,j):
    return 'hold' if j==8 else 'flicker' if (j+g)%2==0 else 'normal'


def level(g,j):
    return None if j==8 else (.62,.78)[(g in (1,2))^(j in (2,3))]


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1652000+seed)
    sign = -1. if (g<2)^(j in (2,3)) else 1.
    return sign*rng.uniform(.015,.078),np.r_[sign*rng.uniform(6.,28.),rng.uniform(-4.,4.,2)]


def placement(g):
    rng = np.random.default_rng(1652100+g)
    return rng.uniform(-.005,.005),rng.uniform(-.005,.005),rng.uniform(-2.,2.)


def clock(g):
    return 'uniform' if sim.clock(g)=='locked' else 'locked'


def alternate(g):
    return g%2==0


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def config():
    with patch.multiple(job,FIRST=FIRST,HEIGHTS=HEIGHTS,OFFERS=OFFERS,style=style,
                        launch=launch,level=level),patch.object(sim,'style',style):
        yield


@contextmanager
def condition(g,mode,receipts,log=None):
    with config(), job.condition(g,clock(g),OBSERVER[mode],receipts) as src:
        dy,dz,angle = placement(g)
        items = []
        for key,(side,_),(hand,y,z,a),offset in src.play.offers(g):
            items.append((key,(side,165200+g),(hand,y+dy,z+dz,a+angle),offset))
        with (patch.multiple(src.play,SCRIPT=cap.JS.stem,path=lambda k:path(k,mode),offers=lambda _:items),
              patch.object(src.play.job.run,'alternate',alternate),
              gap.install(src.play) if mode!='base' else nullcontext(),
              sim.delivery(src.play,g,log) if log is not None else nullcontext()):
            yield src


def generate(g,mode):
    assert not path(g,mode).exists()
    receipts,log = [],[]
    files = [ROOT/'PROTOCOL.md',Path(__file__),job.JS,cap.JS,job.law.response.PRIOR,
             *(Path(m.__file__) for m in (job,job.host,job.camera,job.base,cap,pair,sim,gap,
                                           sys.modules[gap.Vision.__module__]))]
    with condition(g,mode,receipts,log) as src:
        files.extend(Path(m.__file__) for m in (src.play,src.play.job.run))
        src.play.generate(g)
        assert len(receipts)==len(log)==len(OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files+[path(g,mode)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
