"""CL1774. Prospective first attempts with independent optical feedback."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import landing_gain as fit
from .paired_departure import trial, old

ROOT = Path('artifacts/cl1774_landing_play')
FIRST = 177401
JS = Path(__file__).with_suffix('.cjs')
FIT = fit.ROOT/'score.json'
MODES = ('prior','active','erase','frozen')


def curves(i):
    rng = np.random.default_rng(1774500+i)
    slow = np.full((3,1),i%4<2)
    if i//8==2:
        slow[(i+i//4)%3] ^= True
    def response(f,lag,z):
        t = f*np.maximum(0.,np.arange(1,10)-lag)
        v = np.sqrt(1-z*z)
        return 1-np.exp(-t*z)*(np.cos(t*v)+z*np.sin(t*v)/v)
    r = response(np.where(slow,rng.uniform(.65,1.04,(3,1)),rng.uniform(1.29,2.3,(3,1))),
                 np.where(slow,rng.uniform(.72,1.7,(3,1)),rng.uniform(.02,.61,(3,1))),
                 rng.uniform(.44,.95,(3,1)))
    if i>=8:
        r += rng.uniform(.14,.34,(3,1))*(response(rng.uniform(.9,2.7,(3,1)),
                      rng.uniform(.19,1.63,(3,1)),rng.uniform(.23,.66,(3,1)))-r)
    r[:,-1]=1.
    return [r.tolist(),r.tolist()]


def profile(i):
    rng = np.random.default_rng(1774100+i)
    return ((-1)**(i+i//4)*rng.uniform(.65,3.85),int(rng.integers(207,266)),
            (rng.uniform(-.008,.008),rng.uniform(-.008,.008),rng.uniform(-2.8,2.8)),
            rng.uniform(.001,.024),None if i>=24 else (.62,.78)[(i+i//8)%2])


def launch(seed):
    rng = np.random.default_rng(1774200+seed)
    return rng.uniform(-.065,.065),np.r_[rng.uniform(-12.,12.),rng.uniform(-4.,4.,2)]


@contextmanager
def config(mode):
    params = json.loads(FIT.read_bytes())
    def motor():
        return np.array(dict(w=params['w'],erase=mode=='erase'),dtype=object)
    with (patch.multiple(trial,ROOT=ROOT,FIRST=FIRST,JS=JS,MODES=MODES,
          curves=curves,profile=profile,launch=launch,policy=motor,
          select=lambda which,key:which!='prior'),patch.object(old,'ROOT',ROOT)):
        yield


def inputs():
    return [*old.inputs(), Path(__file__),JS,FIT,Path(fit.__file__),ROOT/'PROTOCOL.md']


if __name__=='__main__':
    files = inputs()
    pins = old.src.pins(files)
    for i in range(*map(int,sys.argv[1:])):
        for mode in MODES if i<24 else ('select',):
            if (ROOT/f'cost-{mode}-{i}.json').exists():
                continue
            with config(mode):
                trial.generate(i,mode,pins)
