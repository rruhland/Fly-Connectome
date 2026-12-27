"""CL1813. Independent active offers A,A,A,B,B,A. Hold out the entire roster."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import landing_play as player, gap_cost as gap
from .landing_play import old, trial

ROOT = Path('artifacts/cl1813_repeat_land')
FIRST = 181301
MODES = ('prior','active')


def identity(i):
    group,j = divmod(i,6)
    return 2*group+int(3<=j<=4)


def curves(i):
    k = identity(i)
    rng = np.random.default_rng(1813500+k)
    u = rng.uniform
    slow = np.full((3,1),k%4 in (0,3))
    if k//4 in (1,3):
        slow[(k//2+k)%3] ^= True
    def wave(rate,lag,z):
        t = rate*np.maximum(0.,np.arange(1,10)-lag)
        v = np.sqrt(1.-z*z)
        return 1.-np.exp(-z*t)*(np.cos(t*v)+z*np.sin(t*v)/v)
    s = (3,1)
    x = wave(np.where(slow,u(.64,1.09,s),u(1.25,2.27,s)),
             np.where(slow,u(.71,1.74,s),u(.02,.61,s)),u(.44,.93,s))
    if k//4>=2:
        x += u(.18,.37,s)*(wave(u(.95,2.73,s),u(.14,1.7,s),u(.21,.62,s))-x)
    x[:,-1] = 1.
    return [x.tolist()]*2


def group(i):
    return i//6%4


def profile(i):
    k = identity(i)
    rng = np.random.default_rng(1813100+k)
    u = rng.uniform
    mat = (.60,.76,.64,.80)[(2*(k//4%2)+((k+k//4)%2))%4]
    h = int(np.random.default_rng(1813300+i).integers(207,263))
    return (-1)**(k//2+k)*u(.70,3.8),h,(u(-.008,.008),u(-.008,.008),u(-2.7,2.7)),u(.002,.023),mat


def launch(seed):
    u = np.random.default_rng(1813200+seed).uniform
    return u(-.056,.056),np.r_[u(-10.,10.),u(-4.,4.,2)]


def slot(i):
    # The CL1765 adapter works with 24 consecutive offers per file group.
    return i%24 if i<48 else i-24


@contextmanager
def config(i,mode):
    s = slot(i)
    def validate(fn):
        def call(j):
            assert j==s
            return fn(i)
        return call
    def params(k):
        a,h,p,t,m = profile(k)
        return a,h,p,t,m if k<48 else None
    with (patch.dict(gap.SIM.MISSING,one=()),
          patch.multiple(player,ROOT=ROOT,FIRST=FIRST+i-s,curves=validate(curves),
                         profile=validate(params),launch=launch),
          patch.object(trial,'group',validate(group)),player.config(mode)):
        yield


def inputs():
    return [ROOT/'PROTOCOL.md',Path(__file__),Path(gap.SIM.__file__),Path(gap.__file__),
            player.ROOT/'PROTOCOL.md',*old.inputs(),Path(player.__file__),player.JS,
            player.FIT,Path(player.fit.__file__)]


def generate(i,role,pins):
    mode = role if i<48 else 'select'
    s = slot(i)
    out = ROOT/str(i//24 if i<48 else 2)
    out.mkdir(exist_ok=True)
    if (out/f'cost-{mode}-{s}.json').exists():
        return
    with config(i,mode), patch.object(trial,'ROOT',out):
        trial.generate(s,mode,pins)


if __name__=='__main__':
    pins = old.src.pins(inputs())
    for i in range(*map(int,sys.argv[1:])):
        for k in MODES if i<48 else ('active',):
            generate(i,k,pins)
