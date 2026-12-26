"""CL1519. Reissue CL1518 actively on a new set of simulated hand releases."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import release_learning as base, response_preload as fit

ROOT = Path('artifacts/cl1519_preload_play')
JS = Path(__file__).with_suffix('.cjs')
FIRST = 151901
HEIGHTS = np.random.default_rng(151900).integers(211,259,size=(4,9)).tolist()
OFFERS = (0,1,2,3,4,5,8)
MODES = ('learned','base','frozen','constant')


def level(g,j):
    return None if j==8 else (.84 if j in (2,3) else .62)


def style(g,j):
    if j==8:
        return 'held'
    return 'inward' if (g+j)%2==0 else 'gentle'


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1519000+seed)
    if style(g,j)=='inward':
        return -rng.uniform(.036,.106),np.r_[-rng.uniform(23.,36.),rng.uniform(-4.,4.,2)]
    sign = -1 if g<2 else 1
    return sign*rng.uniform(.010,.045),np.r_[sign*rng.uniform(0.,6.),rng.uniform(-1.,1.,2)]


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def condition(g,mode):
    assert mode in MODES
    with (patch.multiple(base,ROOT=ROOT,FIRST=FIRST,HEIGHTS=HEIGHTS,OFFERS=OFFERS,
                         launch=launch,style=style,level=level),
          base.condition(g,'frozen' if mode=='frozen' else 'online') as run):
        episode = run.play.episode
        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,preloadMode=mode)
                return engine(header,sample)
            with episode(send,*args) as data:
                yield data
        with patch.multiple(run.play,episode=wrap,path=lambda k:path(k,mode),SCRIPT=JS.stem):
            yield run


def generate(g):
    files = [Path(__file__),JS,ROOT/'PROTOCOL.md',fit.MODEL]
    for mode in MODES:
        target = path(g,mode)
        assert not target.exists()
        with condition(g,mode) as run:
            run.play.generate(g)
        files.append(target)
        print(mode,g,base.cpu(),flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(pins=fit.src.pins(files),cpu=base.cpu()),f)
        f.write('\n')


if __name__=='__main__':
    generate(int(sys.argv[1]))
