"""CL1771. Same physical setup, opposite spin, independent rendered observations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import drive_choice as trial, drive_choice_score as old

ROOT = Path('artifacts/cl1771_paired_departure')
FIRST = 177101
SIGNS = ('minus','plus')


def curves(i):
    rng = np.random.default_rng(1771500+i)
    slow = np.full((3,1),i%4<2)
    if i>=8:
        slow[(i+i//4)%3] ^= True
    def response(f, lag, z):
        t = f*np.maximum(0.,np.arange(1,10)-lag)
        v = np.sqrt(1-z*z)
        return 1-np.exp(-t*z)*(np.cos(t*v)+z*np.sin(t*v)/v)
    r = response(np.where(slow,rng.uniform(.68,1.08,(3,1)),rng.uniform(1.35,2.22,(3,1))),
                 np.where(slow,rng.uniform(.75,1.54,(3,1)),rng.uniform(.02,.55,(3,1))),
                 rng.uniform(.48,.90,(3,1)))
    if i%2 or i>=8:
        r += rng.uniform(.14,.32,(3,1))*(response(rng.uniform(.92,2.6,(3,1)),
                      rng.uniform(.2,1.55,(3,1)),rng.uniform(.25,.64,(3,1)))-r)
    r[:,-1]=1.
    return [r.tolist(),r.tolist()]


def profile(i):
    rng = np.random.default_rng(1771100+i)
    return ((-1)**(i//2+i//4)*rng.uniform(.7,3.65),int(rng.integers(209,264)),
            (rng.uniform(-.007,.007),rng.uniform(-.007,.007),rng.uniform(-2.7,2.7)),
            rng.uniform(.002,.022),(.78,.80)[(i+i//4)%2])


def launch(seed,sign):
    rng = np.random.default_rng(1771200+seed)
    return rng.uniform(-.060,.060),np.r_[(-1 if sign=='minus' else 1)*rng.uniform(7.5,11.5),
                                          rng.uniform(-3.5,3.5,2)]


@contextmanager
def pair(sign):
    assert sign in SIGNS
    root = ROOT/sign
    with (patch.multiple(trial,ROOT=root,FIRST=FIRST,curves=curves,profile=profile,
                         launch=lambda seed:launch(seed,sign)),patch.object(old,'ROOT',root)):
        yield


def inputs():
    return [*old.inputs(),ROOT/'PROTOCOL.md',Path(__file__)]


def generate(a,b):
    pins = old.src.pins(inputs())
    for i in range(a,b):
        for sign in SIGNS:
            (ROOT/sign).mkdir(exist_ok=True)
            with pair(sign):
                if not (trial.ROOT/f'cost-prior-{i}.json').exists():
                    trial.generate(i,'prior',pins)


if __name__=='__main__':
    generate(*map(int,sys.argv[1:]))
