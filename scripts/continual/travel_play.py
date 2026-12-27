"""CL1784. Repeated starts. Execute both choices with separate camera feedback."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import travel_lesson as fit
from .paired_departure import trial, old

ROOT = Path('artifacts/cl1784_travel_play')
FIRST = 178401
JS = Path(__file__).with_suffix('.cjs')
FIT = fit.ROOT/'results.json.gz'
MODES = ('prior','active')


def curves(i):
    i = i//4
    rng = np.random.default_rng(1784500+i)
    slow = np.zeros((3,1),dtype=bool)
    def response(f,lag,z):
        t = f*np.maximum(0.,np.arange(1,10)-lag)
        v = np.sqrt(1-z*z)
        return 1-np.exp(-t*z)*(np.cos(t*v)+z*np.sin(t*v)/v)
    r = response(np.where(slow,rng.uniform(.65,1.04,(3,1)),rng.uniform(1.29,2.3,(3,1))),
                 np.where(slow,rng.uniform(.72,1.7,(3,1)),rng.uniform(.02,.61,(3,1))),
                 rng.uniform(.44,.95,(3,1)))
    if i>=3:
        r += rng.uniform(.14,.34,(3,1))*(response(rng.uniform(.9,2.7,(3,1)),
                      rng.uniform(.19,1.63,(3,1)),rng.uniform(.23,.66,(3,1)))-r)
    r[:,-1]=1.
    return [r.tolist(),r.tolist()]


def profile(i):
    k = i//4
    rng = np.random.default_rng(1784100+k)
    return ((-1)**k*rng.uniform(.65,3.85),int(rng.integers(221,247))+(-3,0,4,1)[i%4],
            (rng.uniform(-.008,.008),rng.uniform(-.008,.008),rng.uniform(-2.8,2.8)),
            rng.uniform(.001,.024),None if i>=24 else (.62,.62,.78)[k%3])


def launch(seed):
    rng = np.random.default_rng(1784200+seed)
    return rng.uniform(-.035,.035),np.r_[rng.uniform(-7.,7.),rng.uniform(-4.,4.,2)]


@contextmanager
def config(mode):
    params = fit.pair.read(FIT)
    def motor():
        return np.array(dict(w=params['w'][14]),dtype=object)
    with (patch.multiple(trial,ROOT=ROOT,FIRST=FIRST,JS=JS,MODES=MODES,
          group=lambda i:i//4%4,curves=curves,profile=profile,launch=launch,policy=motor,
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
