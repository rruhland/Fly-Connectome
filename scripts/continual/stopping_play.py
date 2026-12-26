"""CL1530. Active camera and mechanical histories under two exposure clocks."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import release_learning as base, setup_lesson_play as camera, stopping_room as law
from . import host_delivery as host

ROOT = Path('artifacts/cl1530_stopping_play')
JS = Path(__file__).with_suffix('.cjs')
FIRST = 153001
HEIGHTS = np.random.default_rng(153000).integers(211,259,size=(4,9)).tolist()
OFFERS = (0,1,2,3,8)
MODES = ('instant','base','guard','fixed','reset')
CLOCKS = ('uniform','locked')


def level(g,j):
    return None if j==8 else (.69 if j in (1,2) else .62)


def style(g,j):
    if j==8:
        return 'held'
    return 'inward' if (g+j)%2==0 else 'gentle'


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1530000+seed)
    if style(g,j)=='inward':
        return -rng.uniform(.036,.106),np.r_[-rng.uniform(23.,36.),rng.uniform(-4.,4.,2)]
    sign = -1 if g<2 else 1
    return sign*rng.uniform(.010,.045),np.r_[sign*rng.uniform(0.,6.),rng.uniform(-1.,1.,2)]


def path(g,clock,mode):
    return ROOT/f'{clock}-{mode}-{g}.json.gz'


@contextmanager
def condition(g,clock,mode,receipts):
    assert mode in MODES and clock in CLOCKS
    with (patch.multiple(base,ROOT=ROOT,FIRST=FIRST,HEIGHTS=HEIGHTS,OFFERS=OFFERS,
                         launch=launch,style=style,level=level),
          base.condition(g,'frozen' if mode in ('reset','fixed') else 'online') as run,
          camera.schedule(host,clock,receipts)):
        episode = run.play.episode
        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,stopMode=mode)
                return engine(header,sample)
            with episode(send,*args) as data:
                yield data
        with patch.multiple(run.play,episode=wrap,path=lambda k:path(k,clock,mode),SCRIPT=JS.stem):
            yield run


def generate(g):
    files = [Path(__file__),JS,ROOT/'PROTOCOL.md',Path(camera.__file__),Path(host.__file__),
             JS.with_name('position_response.cjs'),law.response.PRIOR]
    exposures = {}
    for clock in CLOCKS:
        exposures[clock] = {}
        for mode in MODES:
            target = path(g,clock,mode)
            assert not target.exists()
            receipts = []
            with condition(g,clock,mode,receipts) as run:
                run.play.generate(g)
            assert len(receipts)==len(OFFERS)
            exposures[clock][mode] = receipts
            files.append(target)
            print(mode,clock,g,base.cpu(),flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(pins=law.source.pins(files),cpu=base.cpu(),receipts=exposures),f)
        f.write('\n')


if __name__=='__main__':
    generate(int(sys.argv[1]))
