"""CL1770 follow-up. Two new series of independent simulated installations."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from .bounce_alternative import ROOT

PLAN = ROOT/"OBSERVER.md"
LOCK = "afac960dc56fb8fe03472b304975a587c9f1ebd6b04b8a738bfd56408a532760"
FIRST = 177001
SERIES = 22
MODES = ("prior","frozen")


def curves(index):
    rng = np.random.default_rng(1770500+index)
    group,i = divmod(index,SERIES)
    slow = np.full((3,1),(i//2+i//4)%2==0)
    if group:
        slow[(i+i//4)%3] ^= True

    def response(rate,delay,z):
        t = rate*np.maximum(0.,np.arange(1,10)-delay)
        f = np.sqrt(1-z**2)
        return 1-np.exp(-z*t)*(np.cos(f*t)+z*np.sin(f*t)/f)

    draw = lambda a,b:rng.uniform(a,b,(3,1))
    y = response(np.where(slow,draw(.60,1.08),draw(1.24,2.25)),
                 np.where(slow,draw(.73,1.70),draw(.01,.64)),draw(.45,.95))
    if group:
        other = response(draw(.82,2.55),draw(.12,1.55),draw(.25,.68))
        y += draw(.14,.36)*(other-y)
    y[:,-1] = 1.
    return [y.tolist(),y.tolist()]


def profile(index):
    rng = np.random.default_rng(1770100+index)
    group,i = divmod(index,SERIES)
    angle = (-1)**(i//4+i//2+group)*rng.uniform(.65,3.8)
    height = int(rng.integers(207,267))
    view = (rng.uniform(-.008,.008),rng.uniform(-.008,.008),rng.uniform(-2.9,2.9))
    age = rng.uniform(.001,.024)
    level = None if i>=20 else (.62,.78)[(i+group)%2]
    return angle,height,view,age,level


def launch(seed):
    rng = np.random.default_rng(1770200+seed)
    return rng.uniform(-.065,.065),np.r_[rng.uniform(-12.,12.),rng.uniform(-4.,4.,2)]


@contextmanager
def series(trial,number):
    if number not in (0,1):
        raise ValueError("Expected series 0 or 1")
    offset = number*SERIES
    with patch.multiple(trial,FIRST=FIRST+offset,ROOT=ROOT/f"arm-{number}",MODES=MODES,
                        group=lambda i:(i+i//4+2*number)%4,launch=launch,JS=trial.source.JS,
                        curves=lambda i:curves(offset+i),profile=lambda i:profile(offset+i),
                        select=lambda *_:False):
        yield


def sources(trial):
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    return [Path(__file__),PLAN,ROOT/"results.json.gz",*trial.sources()]


def main(start,end):
    from . import drive_choice as trial
    assert 0<=start<end<=2*SERIES
    pins = trial.base.src.pins(sources(trial))
    for index in range(start,end):
        number,i = divmod(index,SERIES)
        with series(trial,number):
            trial.ROOT.mkdir(exist_ok=True)
            for mode in MODES:
                trial.generate(i,mode,pins)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
