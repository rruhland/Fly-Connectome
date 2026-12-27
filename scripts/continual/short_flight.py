"""CL1884. New matched short-flight drops. Keep all hidden conditions here."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

from . import depth_rescue as old, desk_deadline as timing
from .depth_rescue import trial, sessions, films, fresh, pair

ROOT = Path("artifacts/cl1884_short_flight")
FIRST = 188401
ROLES = ("online","fixed")


def profile(i):
    g,k = divmod(i,4)
    rng = np.random.default_rng(1884100+old.body(i))
    draw = np.random.default_rng(1884200+i)
    grip = (-1)**(g+int(k==2))*rng.uniform(.9,3.4)+draw.uniform(-.40,.40)
    mount = (*rng.uniform(-.008,.008,2),rng.uniform(-2.6,2.6))
    level = None if i>=24 else (.47,.51,.55,.58,.61,.64)[5-g if k==2 else g]+rng.uniform(-.014,.014)
    return grip,int(draw.integers(174,249)),mount,rng.uniform(.002,.024),level


def curves(i):
    return old.curves(i+480)


def inputs():
    return [*old.inputs(),ROOT/"PROTOCOL.md",Path(__file__),Path(old.__file__),timing.RESULT]


def path(i,k):
    return ROOT/k/f"{fresh.mode(i)}-{i}.json.gz"


def law(k):
    return dict(old.law(k),polarity=0)


@contextmanager
def config(i,k):
    with (patch.multiple(sessions.study,FIRST=FIRST,curves=curves,profile=profile,
                         launch=fresh.launch,group=lambda j:(j//4)%4,slot=lambda j:j),
          sessions.base.config(i,fresh.mode(i),ROOT/k),
          patch.multiple(trial,JS=old.JS,policy=lambda:np.array(law(k),dtype=object))):
        yield


def generate(stream):
    pins = films.src.pins(inputs())
    for i in range(stream,28,3):
        for k in ROLES:
            dest = ROOT/k
            if (dest/f"cost-{fresh.mode(i)}-{i}.json").exists():
                continue
            dest.mkdir(exist_ok=True)
            with config(i,k):
                trial.generate(i,fresh.mode(i),pins)


if __name__=="__main__":
    generate(int(sys.argv[1]))
