"""CL1383. Test unseen response speeds with fresh independent camera feedback."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import short_follow as panel, group_response as fit
from .short_follow import play,ROLES,INITIAL,weights,player,camera_carry,changing_clock,desk

ROOT = Path('artifacts/cl1383_group_play')
MODEL = ROOT/'policy.json'
MODES = ('online','initial','previous')
MODE = MODES[0]
FIRST = 138301
LEVEL = (.54,.61)
LAGS = (-.85,.85,.85,-.85)
ANGLES = ((-3.4,3.1),(3.3,-3.5),(-3.1,3.4),(3.5,-3.4))
HEIGHTS = ((236,252,221,240,246,216,226,258,217),(215,255,231,248,211,235,243,225,231),
           (223,234,251,212,260,242,245,223,216),(249,215,242,231,216,253,220,238,236))


def level(g,j):
    return None if j==8 else LEVEL[(g in (1,3))^bool(2<=j<=4)]


def spin(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(seed+1383100)
    sign = 1 if g in (0,2) and 3<=j<=5 else -1
    return np.r_[sign*rng.uniform(14,26),rng.uniform(-5.,5.,2)]


def offers(g):
    rng = np.random.default_rng(1383000+g)
    offset = rng.uniform(-1.15,1.15)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.5,1.5)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = (g,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,1) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((5-g)%4,23830+g),wrist,offset


def policy():
    d = json.loads(fit.MODEL.read_text())
    w = d['models']['group']['w']
    motor = dict(one=w[:44],pair=w[:44],common=w[44:])
    return dict(motor=motor,best=motor,w=[0.]*6,training=d['training'])


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    assert policy()==json.loads(MODEL.read_text())
    previous = MODE=='previous'
    model = fit.source.run.MODEL if previous else MODEL
    with (patch.dict(os.environ,CL1383_LAG=str(LAGS[g])),
          patch.multiple(panel,FIRST=FIRST,ANGLES=ANGLES,HEIGHTS=HEIGHTS,spin=spin,
                         offers=offers,level=level,LEVEL=LEVEL,ROOT=ROOT,MODE=MODE),
          patch.object(panel.prior,'MODEL',model),panel.setup(g)):
        inner = play.episode
        @contextmanager
        def episode(engine,*args):
            def send(header,sample):
                if previous and header and header.get('commands'):
                    header = dict(header,association='online')
                    if 'choice' in header:
                        header['choice']['motor']['common'] = [0.]*10
                return engine(header,sample)
            with inner(send,*args) as output:
                yield output
        with patch.multiple(play,episode=episode,SCRIPT='group_play'):
            yield


if __name__=='__main__':
    if sys.argv[1]=='policy':
        MODEL.write_text(json.dumps(policy(),allow_nan=False)+'\n')
    else:
        slot = int(sys.argv[1])
        MODE = MODES[slot//4]
        path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with setup(slot%4):
            play.generate(slot%4)
