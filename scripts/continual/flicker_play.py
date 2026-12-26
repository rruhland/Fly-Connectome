"""CL1642. Full camera play with unannounced interruptions in side tracking."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import paired_position as pair
from .paired_position import job,cap,fit

ROOT = Path('artifacts/cl1642_flicker_play')
MODES = ('base','cap','paired')
FIRST = 164201
HEIGHTS = np.random.default_rng(164200).integers(211,259,(4,9)).tolist()
MISSING = {'normal':(), 'one':(0,), 'flicker':(0,2), 'lost':(0,1,2), 'hold':()}


def style(g,j):
    return 'hold' if j==8 else list(MISSING)[(g+j)%4]


def launch(seed):
    rng = np.random.default_rng(1642000+seed)
    return rng.choice([-1,1])*rng.uniform(.01,.094),np.r_[
            rng.choice([-1,1])*rng.uniform(4.,31.),rng.uniform(-4.,4.,2)]


def level(g,j):
    return None if j==8 else (.60,.81)[int(bool(g%2)^(j in (1,2)))]


def clock(g):
    return 'locked' if g in (1,2) else 'uniform'


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def config():
    with patch.multiple(job,FIRST=FIRST,HEIGHTS=HEIGHTS,OFFERS=(0,1,2,3,8),
                        style=style,launch=launch,level=level):
        yield


@contextmanager
def delivery(play,g,log):
    episode = play.episode
    @contextmanager
    def wrap(engine,group,item,*args):
        j = item[0][3]
        lost = MISSING[style(g,j)]
        changes = []
        log.append(changes)
        with episode(engine,group,item,*args) as record:
            class Interrupted(play.sim.play.Images):
                def read(self,now,sample,overlay=None):
                    for row,wrist in super().read(now,sample,overlay):
                        if row['stamp']>=.200 and len(changes)<3:
                            remove = len(changes) in lost
                            changes.append(dict(stamp=row['stamp'],read=now,mark=row['ball'],remove=remove))
                            if remove:
                                row = dict(row,ball=None)
                        yield row,wrist
            with patch.object(play.sim.play,'Images',Interrupted):
                yield record
    with patch.object(play,'episode',wrap):
        yield


@contextmanager
def condition(g,mode,receipts,log=None):
    with config(),job.condition(g,clock(g),'instant',receipts) as src:
        script = dict(base=job.JS,cap=cap.JS,paired=pair.JS)[mode]
        with (patch.multiple(src.play,SCRIPT=script.stem,path=lambda k:path(k,mode)),
              pair.couple(src.play) if mode=='paired' else nullcontext(),
              delivery(src.play,g,log) if log is not None else nullcontext()):
            yield src


def generate(g,mode):
    target = path(g,mode)
    assert not target.exists() and mode in MODES
    files = [ROOT/'PROTOCOL.md',Path(__file__),pair.JS,job.JS,cap.JS,job.law.response.PRIOR,
             *(Path(m.__file__) for m in (job,job.host,job.camera,job.base,cap,pair))]
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as src:
        src.play.generate(g)
        assert len(receipts)==len(log)==len(job.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as out:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files+[target]),receipts=receipts,log=log),
                  out,allow_nan=False)
        out.write('\n')
    print(g,mode,job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])
